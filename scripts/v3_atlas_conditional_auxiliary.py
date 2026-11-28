"""Train conditional ADD on fixed targets and score matched T03 free rollouts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter

import mdtraj as md
import numpy as np
from scipy.stats import rankdata
import torch

from prism.v2 import atlas
from prism.v2.context_projector import GainRanker
from prism.v2.labels import circular_initial_core
from prism.v2.operators import MappingSpec, Variable, execute, gyration
from prism.v2.query_projector import _operand_supports
from prism.v2.region_proposer import query_features
from prism.v2.relational_dynamics import KINDS, PARAMETERS, chart, generate_paths, load_model, wrap
from prism.v2.sidechain_proposer import expanded_bank, fit_region_ranker
from prism.v2.taskspec import parse_task
from prism.v3 import conditional_auxiliary as aux
from prism.v3.alignment_inputs import build_alignment_suite
from prism.v3.t03_critics import forecast_cdf, path_summary, scored_cdf
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_evaluate_deployed_prism as deploy
from scripts import v2_rollout_proposed_t03 as prior
from scripts import v2_train_region_proposer as base
from scripts import v2_train_relational_dynamics as dynamics
from scripts import v3_atlas_alignment as alignment
from scripts.v2_benchmark_atlas_second_add import read_gzip
from scripts.v2_train_open_relational_projector import writez

DEST = prior.DEST.with_name("atlas_v3_conditional_auxiliary_v1")
CONFIG = DEST / "config.json"
SITE_REGISTRY = prior.REFERENCE / "config.json"
LABELS = prior.REFERENCE / "raw.json.gz"
FAMILIES = ("T03", "T04")
MODES = ("attention", "pooled", "blind")
ARMS = ("target3", "target4", "attention", "pooled", "blind", "finite_search", "swapped_region", "nearest")
OPERATORS = ("torsion", "distance", "angle", "soft_contact")
RULES = tuple((k, part) for k in OPERATORS for part in ("near", "far"))


def freeze():
    roster = base.frozen()
    if len(roster["train"]) != 120 or len(roster["development"]) != 111:
        raise ValueError("unexpected ATLAS cohort")
    parent = alignment.DEST
    source = [base.CONFIG, SITE_REGISTRY, prior.DEST / "config.json", parent / "fit.json", alignment.CONFIG,
              Path(__file__).resolve().relative_to(Path.cwd()), Path("prism/v3/conditional_auxiliary.py"),
              Path("prism/v3/alignment.py"), Path("prism/v3/alignment_inputs.py"),
              Path("prism/v2/region_proposer.py"), Path("prism/v2/sidechain_proposer.py"),
              Path("prism/v2/taskspec.py"), Path("prism/v2/labels.py"),
              Path("prism/v2/relational_dynamics.py"), Path("scripts/v2_train_relational_dynamics.py")]
    source.extend(parent / f"{mode}.pt" for mode in MODES)
    source.extend(Path(x.__file__).resolve().relative_to(Path.cwd()) for x in (base, coverage))
    coverage._write(CONFIG, dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        sources={str(p): base.file_hash(p) for p in source},
        labels_sha256=base.read(prior.DEST / "config.json")["reference_sha256"],
        training_trajectories=120, independent_development_trajectories=111,
        representation_families=FAMILIES, rollout_family="T03",
        semantics="Same 2 ns observation, 0.1 ns grid, registered T03 risk set, 5 ns paths and 49-lead Brier. "
                  "For T04 train only, retain original contact eligibility and terminal risk.",
        ranks="Train with within-R1 chronological conditional Brier. Keep the three target samples "
              "and compare exactly one additional physical measurement with a fourth target sample. "
              "Three models use frozen static v3 scorer plus the separately fitted conditional head. "
              "Task-blind only sees candidate geometry, motion and its frozen blind score; all use ridge.",
        representation_blocks=dict(fit=[80, 426, 5], score=[570, 946, 5]),
        selectors=["explicit conditional ranker", "matched pooled", "matched task-blind",
                   "best training-only typed local/nonlocal rule", "same-protein alternate-query selector",
                   "nearest physical candidate"],
        crossover="Known AST target and alias/reversal excluded from every ADD list. Layout trial budget "
                  "permits two scalar variables; label TaskSpec not altered. Each nonbaseline carries four "
                  "float64 values. Known initial basin is readout metadata common across arms.",
        dynamics="Fit one task-independent set model on R1 fixed and random legal one-/two-variable layouts, "
                 "with prescribed H3, H4 and H3+H1. All measured arms use this exact model.",
        seed=20261203, seeds=[20261127, 20261128, 20261129], draws=32, stride_ns=.1, horizon_frames=50,
        observed_frames=21, ridge=.05, near_nm=.8, finite_search_rules=RULES, layout_budget=dict(max_dim=2,
                    max_history_ns=2., max_program_nodes=32), arms=ARMS, minimum_effect_brier=.01,
        evaluation="Separate untouched future scoring after physical forecasts are sealed. Development reused; "
                   "R1 unseen/R2/R3 reported separately, confirmation/test sealed.",
    ))


def registered():
    cfg = base.read(CONFIG)
    if any(base.file_hash(Path(p)) != checksum for p, checksum in cfg["sources"].items()):
        raise ValueError("frozen auxiliary sources changed")
    return cfg, base.frozen()


def install(cfg, fit=False):
    global CFG, MODELS, RANKERS, FINITE, DYNAMICS
    torch.set_num_threads(1)
    CFG = cfg
    align_cfg = alignment.frozen()
    MODELS = {}
    for mode in MODES:
        model = alignment.create_model(align_cfg, mode)
        model.load_state_dict(torch.load(alignment.DEST / f"{mode}.pt", map_location="cpu", weights_only=True))
        MODELS[mode] = model.eval()
    if fit:
        state = base.read(DEST / "fit.json")
        if (state["config_sha256"] != base.file_hash(CONFIG)
                or state["dynamics_sha256"] != base.file_hash(DEST / "dynamics.json")):
            raise ValueError("wrong conditional ranker or dynamics checkpoint")
        RANKERS = {mode: GainRanker(*(np.asarray(data[k]) for k in ("mean", "scale", "coef")), data["intercept"])
                   for mode, data in state["rankers"].items()}
        FINITE = {family: tuple(rule) for family, rule in state["finite_search"].items()}
        DYNAMICS = load_model(DEST / "dynamics.json")


def raw_tasks(root, case, *, train=False):
    tasks = [("T03", parse_task(base.rotamer_dsl(q))) for q in base.rotamer.native_queries(root, case)]
    if train:
        tasks += [(q["family"], parse_task(q["task"])) for q in case["queries"] if q["family"] in FAMILIES]
    return tasks


def physical_tables(reference, observed, tasks):
    candidates = expanded_bank(reference)
    values = np.stack([execute(candidate.node, observed) for candidate in candidates])
    if not np.isfinite(values).all():
        raise ValueError("nonfinite physical candidate trace")
    kinds = tuple(candidate.node.op for candidate in candidates)
    references = np.array([candidate.reference_value for candidate in candidates])
    for kind, value in zip(kinds, references, strict=True):
        chart(kind, value)
    targets = [(execute(task.observable, observed), float(execute(task.observable, reference)[0]))
               for _, task in tasks]
    return candidates, kinds, values, references, targets


def static_context(reference, tasks, candidates, kinds):
    ins = build_alignment_suite([task for _, task in tasks], reference, reference, candidates)
    budget = CFG["layout_budget"]
    priors, fixed, eligibility = [], [], []
    for (_, task), item in zip(tasks, ins, strict=True):
        ref = item.task_operand_indices
        candidate_mask = []
        for candidate, groups in zip(candidates, item.operand_indices, strict=True):
            direct = candidate.node == task.observable or (
                task.observable.op == "torsion" and aux.same_torsion(candidate.node.op, groups, ref))
            if candidate.node.op == task.observable.op == "distance":
                direct |= frozenset(groups) == frozenset(ref) and candidate.node.args[2:] == task.observable.args[2:]
            pair = MappingSpec((Variable("target", task.observable), Variable("auxiliary", candidate.node)))
            candidate_mask.append(not direct and pair.dim <= budget["max_dim"]
                                  and pair.n_nodes <= budget["max_program_nodes"])
        allowed = np.asarray(candidate_mask) & item.eligible.numpy()
        if not allowed.any():
            raise ValueError("no non-equivalent auxiliary satisfies the frozen budget")
        with torch.no_grad():
            static = {mode: rankdata(model(item).numpy()) / len(candidates) for mode, model in MODELS.items()}
        fields = query_features(task, reference, reference, candidates, static_only=True)[:, :8]
        priors.append(static)
        fixed.append(fields)
        eligibility.append(allowed)
    return tuple(zip(priors, fixed, eligibility, strict=True))


def features(task, target, values, kinds, references, ctx):
    priors, fixed, eligible = ctx
    relative = values - references[:, None]
    circular = np.array(kinds) == "torsion"
    motion = np.where(circular[:, None], wrap(relative), relative / np.maximum(np.abs(references[:, None]), .2))
    velocity = np.mean(np.abs(np.diff(motion, axis=-1)), axis=-1)
    movement = np.arcsinh(np.column_stack((motion[:, -1], motion.mean(1), motion.std(1), velocity)))
    identity = np.array(kinds)[:, None] == np.array(OPERATORS)
    common = np.column_stack((fixed[:, :4], identity, movement))
    site = np.column_stack((np.arcsinh(fixed[:, 4:8]),
                            np.broadcast_to(float(task.observable.op == "torsion"), (len(values),)),
                            aux.prefix_relationships(task.observable.op, target, values, kinds)))
    features = {mode: np.column_stack((common, site, priors[mode])) for mode in ("attention", "pooled")}
    features["blind"] = np.column_stack((common, priors["blind"]))
    return features, eligible


def rule_choices(kinds, fixed, mask, threshold):
    distance = fixed[:, 7]
    nearest = int(np.argmin(np.where(mask, distance, np.inf)))
    choices = {}
    for kind, part in RULES:
        eligible = mask & (np.asarray(kinds) == kind) & ((distance <= threshold) == (part == "near"))
        choices[kind, part] = int(np.argmin(np.where(eligible, distance, np.inf))) if eligible.any() else nearest
    return nearest, choices


def train_case(case):
    started = perf_counter()
    root = deploy.source_root()
    replica, stride = base.kernel.geometry(root, case)
    trajectory = atlas.build_structure(replica, np.arange(0, replica.n_frames, stride))
    reference = replace(trajectory, xyz_nm=md.load_pdb(str(root / case["pdb"])).xyz.astype(float))
    tasks = raw_tasks(root, case, train=True)
    candidates, kinds, values, references, targets = physical_tables(reference, trajectory, tasks)
    context = static_context(reference, tasks, candidates, kinds)
    observed = CFG["observed_frames"]
    fit_start, score_start = (np.arange(*CFG["representation_blocks"][key]) for key in ("fit", "score"))
    origins = np.arange(observed - 1, trajectory.n_frames - 1, 19)
    rng = np.random.default_rng(int.from_bytes(sha256(f"{case['cluster']}:{CFG['seed']}".encode()).digest()[:8], "big"))
    states, rows, skipped = [], [], []
    for (family, task), (target, target_reference), ctx in zip(tasks, targets, context, strict=True):
        mask = ctx[2]
        feature, _ = features(task, target[:observed], values[:, :observed], kinds, references, ctx)
        candidates_used = [int(rng.choice(np.flatnonzero(mask & (np.array(kinds) == k))))
                           for k in OPERATORS if np.any(mask & (np.array(kinds) == k))]
        for length in (3, 4):
            states.append(aux.transition_examples((task.observable.op,), (target,), (target_reference,),
                                                  (length,), origins))
        nearest, finite = rule_choices(kinds, ctx[1], mask, CFG["near_nm"])
        for i in sorted({nearest, *candidates_used}):
            states.append(aux.transition_examples((task.observable.op, kinds[i]), (target, values[i]),
                                                  (target_reference, references[i]), (3, 1), origins))
        fit, yfit = base.responses(family, task, target, fit_start)
        held, yheld = base.responses(family, task, target, score_start)
        if len(fit) < 8 or len(held) < 8:
            skipped.append(dict(family=family, id=task.id, fit=len(fit), score=len(held)))
            continue
        baseline, longer, losses = aux.conditional_risks(
            task.observable.op, target, values[mask], tuple(np.asarray(kinds)[mask]),
            fit, held, yfit, yheld, horizon=task.horizon_frames)
        risk = np.full(len(mask), np.inf)
        risk[mask] = losses
        rows.append(dict(
            family=family, task=task.hash, fit_origins=fit.tolist(), score_origins=held.tolist(),
            eligible=np.flatnonzero(mask), features={mode: matrix[mask] for mode, matrix in feature.items()},
            risk=losses, baseline=baseline, longer=longer, finite=[float(risk[finite[rule]]) for rule in RULES],
            best=int(np.argmin(risk)), best_program=repr(candidates[int(np.argmin(risk))].node),
        ))
    rg = gyration()
    states.append(aux.transition_examples(("gyration",), (execute(rg, trajectory),),
                                          (float(execute(rg, reference)[0]),), (3,), origins))
    if coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("changed training trajectory")
    table = tuple(np.concatenate(column) for column in zip(*states, strict=True))
    return case["cluster"], rows, table, skipped, perf_counter() - started


def train(workers):
    cfg, roster = registered()
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=install, initargs=(cfg,)) as pool:
        cases = list(pool.map(train_case, roster["train"]))
    gathered = [(cluster, row) for cluster, rows, *_ in cases for row in rows]
    count = Counter((cluster, row["family"]) for cluster, row in gathered)
    family_sizes = Counter(family for _, family in count)
    learned = {}
    for mode in MODES:
        entries = [(row["features"][mode], row["longer"] - row["risk"],
                    1 / (family_sizes[row["family"]] * count[cluster, row["family"]]))
                   for cluster, row in gathered]
        ranker = fit_region_ranker(entries, [], match_weight=0., ridge=cfg["ridge"])
        learned[mode] = {k: np.asarray(getattr(ranker, k)).tolist() for k in ("mean", "scale", "coef", "intercept")}
    finite, stages = {}, {}
    for family in FAMILIES:
        per_group = defaultdict(list)
        for cluster, row in gathered:
            if row["family"] == family:
                per_group[cluster].append(row)
        per_rule = np.mean([np.mean([r["finite"] for r in rows], axis=0) for rows in per_group.values()], axis=0)
        choice = int(np.argmin(per_rule))
        finite[family] = RULES[choice]
        stages[family] = dict(clusters=len(per_group), queries=sum(map(len, per_group.values())),
            per_rule=[dict(rule=rule, mean_folded_risk=float(r)) for rule, r in zip(RULES, per_rule, strict=True)],
            target3=float(np.mean([np.mean([r["baseline"] for r in g]) for g in per_group.values()])),
            target4=float(np.mean([np.mean([r["longer"] for r in g]) for g in per_group.values()])),
            future_aware_oracle=float(np.mean([np.mean([r["risk"].min() for r in g]) for g in per_group.values()])))
    x, tags, y = (np.concatenate([table[j] for _, _, table, _, _ in cases]) for j in range(3))
    weights = np.concatenate([np.full(len(table[1]), 1 / len(table[1])) for _, _, table, _, _ in cases])
    model, fit_stats = dynamics.fit_parameters(x, tags, y, weights)
    physical = DEST / "dynamics.json"
    coverage._write(physical, dict(schema=dynamics.SCHEMA, kinds=KINDS, stride_ns=model.stride_ns,
                                  parameters={k: getattr(model, k).tolist() for k in PARAMETERS}, stats=fit_stats))
    output = DEST / "r1_probe.json.gz"
    if output.exists():
        raise FileExistsError(output)
    writez(output, [dict(cluster=cluster, skipped=skips,
                         probes=[{**{k: v for k, v in row.items() if k not in {"features", "risk", "eligible"}},
                                  "risk": row["risk"].tolist(), "eligible": row["eligible"].tolist()} for row in rows])
                    for cluster, rows, _, skips, _ in cases])
    coverage._write(DEST / "fit.json", dict(config_sha256=base.file_hash(CONFIG), rankers=learned,
        finite_search=finite, aggregate_r1_probes=stages, probe_sha256=base.file_hash(output),
        dynamics_sha256=base.file_hash(physical), candidate_rows=sum(len(r["risk"]) for _, r in gathered),
        train_seconds=perf_counter() - started, worker_seconds=sum(row[-1] for row in cases), failures=[]))
    print("registered R1 fits", {f: dict(queries=v["queries"], target4=v["target4"], oracle=v["future_aware_oracle"])
                                  for f, v in stages.items()}, "dynamics rows", len(tags), flush=True)


def key(row):
    return tuple(row[x] for x in ("track", "system", "replica", "origin", "query"))


def seed_for(*parts):
    return int.from_bytes(sha256(":".join(map(str, parts)).encode()).digest()[:8], "big")


def atom_snapshot(node, reference):
    return [[[str(reference.chain_id[i]), int(reference.residue_index[i]), str(reference.atom_name[i])]
             for i in group] for group in _operand_supports(node, reference)]


def forecast_case(argument):
    case, sites = argument
    started = perf_counter()
    root = deploy.source_root()
    replica, stride = base.kernel.geometry(root, case)
    history_count, horizon = CFG["observed_frames"], CFG["horizon_frames"]
    origins = list(coverage.window_origins((replica.n_frames - 1) // stride + 1, history_count, horizon))
    indices = np.unique(np.concatenate([np.arange(o + 1 - history_count, o + 1) for o in origins]))
    # Extract only the union of permitted prefixes for the registered start sites.
    permitted = atlas.build_structure(replica, indices * stride)
    reference = replace(permitted, xyz_nm=md.load_pdb(str(root / case["pdb"])).xyz.astype(float))
    tasks = [("T03", parse_task(base.rotamer_dsl(q))) for q in sites]
    candidates, kinds, values, references, targets = physical_tables(reference, permitted, tasks)
    context = static_context(reference, tasks, candidates, kinds)
    rules = [rule_choices(kinds, ctx[1], ctx[2], CFG["near_nm"]) for ctx in context]
    records, groups = [], defaultdict(list)
    choice_arrays = np.asarray(kinds)
    for origin in origins:
        prefix = np.searchsorted(indices, np.arange(origin + 1 - history_count, origin + 1))
        subset = values[:, prefix]
        score = []
        for (_, task), (target, _), ctx in zip(tasks, targets, context, strict=True):
            data, _ = features(task, target[prefix], subset, kinds, references, ctx)
            score.append({mode: RANKERS[mode].predict(matrix) for mode, matrix in data.items()})
        for i, ((family, task), (target, target_reference), ctx) in enumerate(zip(tasks, targets, context, strict=True)):
            observed = target[prefix]
            basin = circular_initial_core(task, observed)
            if basin is None:
                continue
            enabled = ctx[2]
            selected = {mode: int(np.argmax(np.where(enabled, score[i][mode], -np.inf))) for mode in MODES}
            selected["nearest"], entries = rules[i]
            selected["finite_search"] = entries[FINITE[family]]
            same_kind = enabled & (choice_arrays == kinds[selected["attention"]])
            alternate = (i + 1) % len(tasks)
            selected["swapped_region"] = int(np.argmax(np.where(same_kind, score[alternate]["attention"], -np.inf)))
            scenarios = {"target3": None, "target4": None, **selected}
            result = dict(**{k: case[k] for k in ("system", "cluster", "track", "replica")},
                          origin=origin, query=task.id, task_sha256=task.hash, initial_basin=basin, arms={},
                          target_atoms=atom_snapshot(task.observable, reference))
            row_index = len(records)
            records.append(result)
            for arm, candidate in scenarios.items():
                history = aux.hold_layout(observed, None if candidate is None else subset[candidate],
                                          extended=arm == "target4")
                types = (task.observable.op,)
                static = (target_reference,)
                nodes = (task.observable,)
                if candidate is not None:
                    types += (kinds[candidate],)
                    static += (references[candidate],)
                    nodes += (candidates[candidate].node,)
                groups[(arm, types)].append((row_index, history, static, basin))
                encoded = json.dumps([repr(node) for node in nodes], separators=(",", ":")).encode()
                result["arms"][arm] = dict(
                    target_history=history[0].tolist(), physical_history=[slot.tolist() for slot in history],
                    retained_bytes=sum(slot.nbytes for slot in history), operator=types,
                    atom_addresses=[atom_snapshot(node, reference) for node in nodes],
                    mapping_sha256=sha256(encoded).hexdigest(), program_text_bytes=len(encoded),
                    candidate=candidate, cdf=[], path_sha256=[], physical=[],
                )
    timing = Counter()
    for (arm, types), entries in groups.items():
        begin = perf_counter()
        history = [np.stack([row[1][j] for row in entries]) for j in range(len(types))]
        static = [np.array([row[2][j] for row in entries]) for j in range(len(types))]
        for seed in CFG["seeds"]:
            noise = np.stack([np.random.default_rng(seed_for(*key(records[row[0]]), seed))
                              .standard_normal((CFG["draws"], horizon, 2))[..., :len(types)]
                              for row in entries])
            draws = generate_paths(DYNAMICS, types, history, static, innovations=noise)
            for (i, _, _, basin), paths in zip(entries, draws, strict=True):
                holder = records[i]["arms"][arm]
                holder["cdf"].append(forecast_cdf(paths[:, :, 0], basin).tolist())
                holder["path_sha256"].append(sha256(paths.tobytes()).hexdigest())
                holder["physical"].append(path_summary(paths[:, :, 0]))
        timing[arm] += perf_counter() - begin
    if coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("changed development trajectory")
    return records, dict(timing), perf_counter() - started


def forecast(workers):
    cfg, roster = registered()
    site_rows = {(case["track"], case["system"], case["replica"]): case["queries"]
                 for case in base.read(SITE_REGISTRY)["cases"] if case["track"] != "train"}
    cases = [(row, site_rows[row["track"], row["system"], row["replica"]]) for row in roster["development"]]
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=install, initargs=(cfg, True)) as pool:
        parts = list(pool.map(forecast_case, cases))
    records = [row for group, _, _ in parts for row in group]
    if len(records) != 2961 or len({key(row) for row in records}) != len(records):
        raise ValueError("incomplete independent registered T03 coverage")
    timings = Counter()
    for _, part, _ in parts:
        timings.update(part)
    output = DEST / "forecast.json.gz"
    if output.exists():
        raise FileExistsError(output)
    writez(output, dict(fit_sha256=base.file_hash(DEST / "fit.json"), rows=records, failures=[],
                        forecast_wall_seconds=perf_counter() - started, by_arm_worker_seconds=dict(timings),
                        worker_seconds=sum(p[2] for p in parts)))
    print("sealed conditional-layout rollouts", len(records), "wall seconds", perf_counter() - started, flush=True)


def score():
    cfg, _ = registered()
    output = DEST / "forecast.json.gz"
    stored = read_gzip(output)
    if stored["fit_sha256"] != base.file_hash(DEST / "fit.json") or base.file_hash(LABELS) != cfg["labels_sha256"]:
        raise ValueError("incorrect forecasting checkpoint or native outcomes")
    references = {key(r): r["event_lead"] for r in read_gzip(LABELS)["rows"]}
    if {key(row) for row in stored["rows"]} != references.keys():
        raise ValueError("T03 task windows changed")
    raw, groups = [], defaultdict(lambda: defaultdict(list))
    for row in stored["rows"]:
        onset = references[key(row)]
        four = row["arms"]["target4"]["target_history"]
        base_three = row["arms"]["target3"]["target_history"]
        if four[-3:] != base_three:
            raise ValueError("additional-history control does not contain the identical three samples")
        for arm, layout in row["arms"].items():
            if arm != "target4" and layout["target_history"] != base_three:
                raise ValueError("changed the fixed target retention")
            if layout["retained_bytes"] != (24 if arm == "target3" else 32):
                raise ValueError("unmatched retained-state size")
        sample = {arm: scored_cdf(data["cdf"], onset).tolist() for arm, data in row["arms"].items()}
        result = dict(identity=key(row), cluster=row["cluster"], event_lead=onset, scores=sample,
                      same_binding={arm: row["arms"]["attention"]["mapping_sha256"] == data["mapping_sha256"]
                                    for arm, data in row["arms"].items()},
                      physical={arm: float(np.mean([p["core_transition_fraction"] for p in data["physical"]]))
                                for arm, data in row["arms"].items()})
        raw.append(result)
        groups[row["track"]][row["cluster"]].append(result)
    report = {}
    leads = np.arange(1, cfg["horizon_frames"])
    by_key = {key(row): row for row in stored["rows"]}
    for track, clusters in groups.items():
        risks = {arm: np.array([np.mean([r["scores"][arm] for r in rows]) for rows in clusters.values()])
                 for arm in ARMS}
        bootstrap = np.random.default_rng(cfg["seed"]).integers(len(clusters), size=(5000, len(clusters)))
        deltas = {arm: risks["attention"] - risks[arm] for arm in ARMS if arm != "attention"}
        flat = [r for rows in clusters.values() for r in rows]
        report[track] = dict(
            windows=len(flat), clusters=len(clusters), events=sum(r["event_lead"] is not None for r in flat),
            brier={arm: float(risks[arm].mean()) for arm in ARMS},
            attention_minus={arm: dict(delta=float(value.mean()),
                ci95=np.quantile(value[bootstrap].mean(axis=1), [.025, .975]).tolist())
                for arm, value in deltas.items()},
            hard_action_equal_to_attention={arm: sum(r["same_binding"][arm] for r in flat) for arm in ARMS},
            curve={arm: np.mean([np.mean([by_key[r["identity"]]["arms"][arm]["cdf"] for r in rows], axis=(0, 1))
                                       for rows in clusters.values()], axis=0).tolist() for arm in ARMS},
            observed_curve=np.mean([np.mean([leads >= (r["event_lead"] or cfg["horizon_frames"]) for r in rows], axis=0)
                                   for rows in clusters.values()], axis=0).tolist(),
            core_change={arm: float(np.mean([np.mean([r["physical"][arm] for r in rows])
                                             for rows in clusters.values()])) for arm in ARMS},
        )
    result_path = DEST / "scores.json.gz"
    if result_path.exists():
        raise FileExistsError(result_path)
    writez(result_path, raw)
    coverage._write(DEST / "summary.json", dict(forecast_sha256=base.file_hash(output),
        config_sha256=base.file_hash(CONFIG), scores_sha256=base.file_hash(result_path),
        tracks=report, failure_count=0, elapsed_forecast_seconds=stored["forecast_wall_seconds"]))
    print({track: {k: v[k] for k in ("windows", "brier", "attention_minus")} for track, v in report.items()},
          flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "train", "forecast", "score"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.stage in {"train", "forecast"}:
        {"train": train, "forecast": forecast}[args.stage](args.workers)
    else:
        {"freeze": freeze, "score": score}[args.stage]()
