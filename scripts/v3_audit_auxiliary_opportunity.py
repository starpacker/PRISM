"""Audit training-only auxiliary signal before learning a sequential selector."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import subprocess
from time import perf_counter

import mdtraj as md
import numpy as np

from prism.v2 import atlas
from prism.v2.operators import MappingSpec, Variable, execute
from prism.v2.query_projector import _operand_supports
from prism.v2.sidechain_proposer import expanded_bank
from prism.v3 import auxiliary_opportunity as probe
from scripts import v2_train_region_proposer as native

PREVIOUS = Path("results/benchmark/atlas_v3_auxiliary_opportunity_v1")
DEST = PREVIOUS.with_name("atlas_v3_auxiliary_opportunity_v2")
CONFIG = DEST / "config.json"
DECISIONS = DEST / "decisions.json.gz"
SCORES = DEST / "scores.json.gz"
SUMMARY = DEST / "summary.json"
AUDIT = DEST / "audit.json"
FAMILIES = native.FAMILIES
KINDS = ("angle", "distance", "soft_contact", "torsion")
RULES = tuple(f"{kind}/{part}" for kind in KINDS for part in ("near", "far"))
BASELINES = {"H3": ((0, 3),), "H4": ((0, 4),), "H5": ((0, 5),)}


def freeze():
    if CONFIG.exists():
        raise FileExistsError(CONFIG)
    cases = native.frozen()["train"]
    if (len(cases) != 120 or len({c["cluster"] for c in cases}) != 120
            or any(c["track"] != "train" or c["replica"] != 1 for c in cases)):
        raise ValueError("expected the registered R1-only protein-cluster roster")
    paths = [Path(__file__), native.CONFIG, native.PROTOCOLS, native.CANONICAL,
             Path(native.__file__), Path(native.rotamer.__file__), Path(native.coverage.__file__),
             Path(native.kernel.__file__), Path(native.deploy.__file__), Path(native.rotamer_dsl.__code__.co_filename),
             Path(native.task_for.__code__.co_filename), Path("prism/data.py"),
             *(Path(f"prism/v2/{name}.py") for name in ("atlas", "labels", "operators", "proposer_probes",
                                                          "query_projector", "region_proposer", "sidechain_proposer",
                                                          "taskspec")), Path(probe.__file__),
             Path("prism/v3/conditional_auxiliary.py"), *(PREVIOUS / p for p in ("config.json", "scores.json.gz"))]
    native.coverage._write(CONFIG, dict(
        code_commit=git("rev-parse", "HEAD"), sources={str(p.resolve().relative_to(Path.cwd())): native.file_hash(p)
                                                          for p in paths},
        train=[dict(system=c["system"], cluster=c["cluster"], xtc=c["xtc"]) for c in cases],
        blocks=dict(fit=[30, 316, 3], select=[392, 604, 4], held=[684, 948, 4]),
        minimum_eligible=12, stride_ns=.1, observed_frames=21, horizon_frames=50, t03_layout_max_dim=3,
        ridge=.15, residual_draws=8, analog_radius_nm=.8, balanced_shortlist_per_operator=2,
        folds={cluster: i % 5 for i, cluster in enumerate(sorted(
            (c["cluster"] for c in cases), key=lambda c: sha256(f"20261208:{c}".encode()).digest()))},
        seed=20261208, bootstrap_draws=5000, main_family_interval=.99, brier_effect=.01,
        relative_continuous_effect=.05, minimum_family_clusters=20, minimum_event_clusters=10,
        minimum_disjoint_event_windows=50,
        metrics=dict(T01="empirical CRPS in nm", T02="circular energy on unit-circle embedding",
                     T03="49-lead cumulative incidence Brier", T04="terminal 5 ns event Brier",
                     T11="49-lead cumulative incidence Brier"),
        storage=dict(H3=24, H4=32, H5=40, ADD4=32, ADD5=40, BUNDLE=40, GREEDY=40, REPLACE=40),
        estimand="Representation-critic opportunity with locally calibrated R1 probe, not free rollout. "
                 "A fits the probe, B selects hard layouts, C measures frozen choices. "
                 "Full 2 ns prefixes and 5 ns futures are disjoint across blocks. Only target eligibility may use "
                 "the full prefix. Scored future does not enter selection or model fit. No R2/R3, validation or test.",
        search="Existing expanded typed bank, excluding exact target support/program aliases and empirically constant "
               "candidates. ADD4/ADD5 use all allowed singles. BUNDLE scores all legal pairs among the two best "
               "ADD4 options per operator. GREEDY must retain the best ADD4 member. REPLACE chooses a same-operator, "
               "anchor-disjoint pair using static geometry and ignores validation scores.",
        finite="Nearest legal candidate within each operator × local/nonlocal rule. Choose the rule by equal "
               "training-cluster B-block score (missing rule means target H5 fallback), then apply to a held cluster fold.",
        amendment="T03's original DSL has max_dim=1 for the target-only deployment. Widen only the diagnostic "
                  "layout envelope to three scalar coordinates. Retain native task hash, coordinates, clock, event "
                  "rules and program-node bound. Recompute and verify exact non-T03 score parity with v1.",
        eligibility="Replay prior per-task risk sets with frozen training-only origins. All score arms share origins. "
                    "A and B require minimum eligible origins to select, C coverage separately. Event power also counts "
                    "non-overlapping positive windows within each registered query.",
    ))


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def registered():
    cfg = native.read(CONFIG)
    if any(native.file_hash(Path(p)) != h for p, h in cfg["sources"].items()):
        raise ValueError("a frozen experiment dependency changed")
    return cfg, native.frozen()["train"]


def structure(case, cfg, *, blocks):
    root = native.deploy.source_root()
    replica, stride = native.kernel.geometry(root, case)
    n_frames = (replica.n_frames + stride - 1) // stride
    origins = probe.blocks(cfg["blocks"], history=cfg["observed_frames"], horizon=cfg["horizon_frames"], frames=n_frames)
    last = origins["select" if blocks == "select" else "held"][-1] + cfg["horizon_frames"]
    if blocks == "select":
        indices = np.arange(last + 1)
    else:
        last_fit = origins["fit"][-1] + cfg["horizon_frames"]
        first_held = origins["held"][0] + 1 - cfg["observed_frames"]
        indices = np.r_[np.arange(last_fit + 1), np.arange(first_held, last + 1)]
    observed = atlas.build_structure(replica, indices * stride)
    reference = replace(observed, xyz_nm=md.load_pdb(str(root / case["pdb"])).xyz.astype(float))
    tasks = list(native.task_list(root, case, np.count_nonzero(reference.atom_name == "CA"), native.protocols()))
    if any((t.protocol.history_frames, t.horizon_frames, t.protocol.stride_ns) != (21, 50, .1) for _, t in tasks):
        raise ValueError("registered tasks disagree on their physical clock")
    if native.coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("trajectory identity changed")
    return reference, observed, indices, origins, tasks


def responses(family, task, target, origins):
    if family in ("T01", "T02"):
        return origins, target[origins[:, None] + np.arange(1, task.horizon_frames + 1)]
    if family == "T04":
        # The shared native labeler validates the whole trace. Fill the unsampled gap solely for that check.
        target = np.interp(np.arange(len(target)), np.flatnonzero(np.isfinite(target)), target[np.isfinite(target)])
    return native.responses(family, task, target, origins)


def named(reference, indices):
    return [[str(reference.chain_id[i]), int(reference.residue_index[i]), str(reference.atom_name[i])] for i in indices]


def diagnostic_budget(cfg, family, task):
    if family == "T03" and "t03_layout_max_dim" in cfg:
        return replace(task.budget, max_dim=cfg["t03_layout_max_dim"])
    return task.budget


def scope(reference, task, budget, bank, operands, coordinates):
    target = tuple(tuple(sorted(g)) for g in _operand_supports(task.observable, reference))
    anchors = np.stack([reference.xyz_nm[0, list(g)].mean(axis=0) for g in target])
    distances = np.linalg.norm(coordinates[:, None] - anchors[None], axis=-1).min(axis=1)
    target_op = task.observable.op
    eligible = []
    for i, candidate in enumerate(bank):
        node = candidate.node
        same_support = operands[i] in (target, target[::-1])
        alias = (node == task.observable or same_support and node.op == target_op
                 or same_support and target_op == "distance" and node.op == "soft_contact"
                 and all(len(group) == 1 for group in target))
        mapping = MappingSpec((Variable("target", task.observable), Variable("z2", node)))
        if not alias and budget.allows(mapping, .3):
            eligible.append(i)
    return eligible, distances


def choose_swaps(pair, allowed, kinds, bank, distances):
    used = set(pair)
    result = []
    for index in pair:
        support = set(bank[index].atoms)
        options = [i for i in allowed if i not in used and kinds[i] == kinds[index]
                   and not support.intersection(bank[i].atoms)]
        if not options:
            return None
        winner = min(options, key=lambda i: (abs(distances[i] - distances[index]), i))
        used.add(winner)
        result.append(winner)
    return tuple(sorted(result))


def layout(length, *indices):
    return ((0, length), *((i + 1, 1) for i in indices))


def legal_pair(task, budget, bank, pair):
    members = tuple(Variable(f"z{i}", bank[index].node) for i, index in enumerate(pair, 2))
    mapping = MappingSpec((Variable("target", task.observable), *members))
    return budget.allows(mapping, .2)


def choose_task(cfg, reference, task, family, target, bank, kinds, values, operands, coordinates, origins):
    fit, yfit = responses(family, task, target, origins["fit"])
    select, yselect = responses(family, task, target, origins["select"])
    row = dict(family=family, task_id=task.id, task_hash=task.hash, fit=fit.tolist(), select=select.tolist())
    if min(len(fit), len(select)) < cfg["minimum_eligible"]:
        return dict(row, status="insufficient_fit_or_selection_origins")
    budget = diagnostic_budget(cfg, family, task)
    allowed, distances = scope(reference, task, budget, bank, operands, coordinates)
    allowed = [i for i in allowed if values[i, fit].std() > 1e-7]
    if len(allowed) < 2:
        return dict(row, status="insufficient_physical_candidates")

    def score(layouts):
        return probe.probe_risks(series, operators, layouts, fit, select, yfit, yselect, family,
                                 ridge=cfg["ridge"], draws=cfg["residual_draws"]).mean(axis=1)

    series = np.vstack((target, values))
    operators = (task.observable.op, *kinds)
    candidates4 = score([BASELINES["H4"], *(layout(3, i) for i in allowed)])
    candidates5 = score([BASELINES["H5"], *(layout(4, i) for i in allowed)])
    h3_risk = float(score([BASELINES["H3"]])[0])
    winner4 = allowed[int(candidates4[1:].argmin())]
    winner5 = allowed[int(candidates5[1:].argmin())]
    by_index = np.full(len(bank), np.inf)
    by_index[allowed] = candidates4[1:]
    beam = probe.shortlist(by_index, kinds, cfg["balanced_shortlist_per_operator"])
    pairs = [pair for pair in combinations(beam, 2) if legal_pair(task, budget, bank, pair)]
    actions = dict(BASELINES, ADD4=layout(3, winner4), ADD5=layout(4, winner5))
    pair_risk = []
    if pairs:
        pair_risk = score([layout(3, *pair) for pair in pairs]).tolist()
        order = np.argsort(pair_risk, kind="stable")
        winner = pairs[order[0]]
        actions["BUNDLE"] = layout(3, *winner)
        follow = next((pairs[j] for j in order if winner4 in pairs[j]), None)
        if follow is not None:
            actions["GREEDY"] = layout(3, *follow)
        swap = choose_swaps(winner, allowed, kinds, bank, distances)
        if swap is not None and legal_pair(task, budget, bank, swap):
            actions["REPLACE"] = layout(3, *swap)

    finite = {}
    cand5 = dict(zip(allowed, candidates5[1:].astype(float), strict=True))
    for kind in KINDS:
        for part in ("near", "far"):
            group = [i for i in allowed if kinds[i] == kind
                     and (distances[i] <= cfg["analog_radius_nm"]) == (part == "near")]
            if group:
                index = min(group, key=lambda i: (distances[i], i))
                finite[f"{kind}/{part}"] = [index, cand5[index]]

    involvement = {i for action in actions.values() for i, _ in action if i > 0}
    return dict(row, status="selected", layouts=actions, finite=finite, candidates=allowed,
                ADD4_risk=candidates4[1:].tolist(), ADD5_risk=candidates5[1:].tolist(),
                base_risk=[h3_risk, float(candidates4[0]), float(candidates5[0])],
                beam=beam, pair_candidates=pairs, pair_risk=pair_risk,
                within_anchor={str(i): bool(distances[i - 1] <= cfg["analog_radius_nm"]) for i in sorted(involvement)})


def select_case(job):
    case, cfg = job
    start = perf_counter()
    reference, observed, indices, origins, tasks = structure(case, cfg, blocks="select")
    bank = expanded_bank(reference)
    kinds = tuple(candidate.node.op for candidate in bank)
    values = np.stack([execute(candidate.node, observed) for candidate in bank])
    if not np.isfinite(values).all():
        raise ValueError("nonfinite auxiliary trace on A/B")
    operands = [tuple(tuple(sorted(g)) for g in _operand_supports(c.node, reference)) for c in bank]
    coords = np.stack([reference.xyz_nm[0, list(c.atoms)].mean(axis=0) for c in bank])
    rows = [choose_task(cfg, reference, task, family, execute(task.observable, observed), bank, kinds,
                        values, operands, coords, origins) for family, task in tasks]
    return dict(system=case["system"], cluster=case["cluster"], xtc=case["xtc"], rows=rows,
                bank=[dict(op=c.node.op, program=repr(c.node), atoms=named(reference, c.atoms), name=c.name)
                      for c in bank], read_frames=len(indices), wall_s=perf_counter() - start)


def equal_clusters(rows):
    groups = defaultdict(list)
    for cluster, value in rows:
        groups[cluster].append(value)
    return np.asarray([np.mean(groups[cluster], axis=0) for cluster in sorted(groups)])


def rules_by_fold(records, folds):
    result = {}
    for held in sorted(set(folds.values())):
        by_family = defaultdict(list)
        for case in records:
            if folds[case["cluster"]] == held:
                continue
            for query in case["rows"]:
                if query["status"] != "selected":
                    continue
                baseline = query["base_risk"][2]
                score = np.asarray([query["finite"].get(rule, (None, baseline))[1] for rule in RULES])
                by_family[query["family"]].append((case["cluster"], score - baseline))
        result[str(held)] = {family: RULES[int(equal_clusters(rows).mean(axis=0).argmin())]
                             for family, rows in by_family.items()}
    return result


def parallel(work, jobs, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = []
        for i, row in enumerate(pool.map(work, jobs), 1):
            results.append(row)
            if i % 10 == 0:
                print(f"{work.__name__}: {i} protein clusters", flush=True)
    return results


def select(workers):
    if DECISIONS.exists():
        raise FileExistsError(DECISIONS)
    began = perf_counter()
    cfg, cases = registered()
    records = parallel(select_case, ((c, cfg) for c in cases), workers)
    finite = rules_by_fold(records, cfg["folds"])
    for record in records:
        for row in record["rows"]:
            if row["status"] == "selected":
                rule = finite[str(cfg["folds"][record["cluster"]])][row["family"]]
                found = row["finite"].get(rule)
                row["layouts"]["FINITE"] = BASELINES["H5"] if found is None else layout(4, found[0])
                row["finite_rule"] = rule
                row["finite_fallback"] = found is None
    native.writez(DECISIONS, dict(config_sha256=native.file_hash(CONFIG), workers=workers,
                                  wall_s=perf_counter() - began, finite_by_fold=finite, records=records))


def score_task(cfg, task, family, target, selected, kinds, traces, origins):
    fit, yfit = responses(family, task, target, origins["fit"])
    held, truth = responses(family, task, target, origins["held"])
    if fit.tolist() != selected["fit"]:
        raise ValueError("fit risk set no longer replays")
    label = family in ("T03", "T04", "T11")
    events = held[truth[:, -1] > .5] if label else []
    disjoint = []
    for origin in events:
        if not disjoint or origin - disjoint[-1] >= cfg["observed_frames"] + cfg["horizon_frames"]:
            disjoint.append(int(origin))
    result = dict(family=family, task_id=task.id, task_hash=task.hash, held=held.tolist(),
                  events=len(events), disjoint_events=len(disjoint), status=selected["status"])
    if selected["status"] != "selected" or len(held) < cfg["minimum_eligible"]:
        if selected["status"] == "selected":
            result["status"] = "insufficient_held_origins"
        return result
    arms = selected["layouts"]
    variables = sorted({i for arm in arms.values() for i, _ in arm})
    remap = {index: j for j, index in enumerate(variables)}
    series = np.stack([target, *(traces[i] for i in variables[1:])])
    operators = (task.observable.op, *(kinds[i - 1] for i in variables[1:]))
    by_budget = defaultdict(list)
    for arm, members in arms.items():
        by_budget[sum(frames for _, frames in members)].append((arm, [(remap[i], frames) for i, frames in members]))
    risk = {}
    for group in by_budget.values():
        scores = probe.probe_risks(series, operators, [members for _, members in group], fit, held,
                                   yfit, truth, family, ridge=cfg["ridge"], draws=cfg["residual_draws"])
        risk.update((arm, values.tolist()) for (arm, _), values in zip(group, scores, strict=True))
    return dict(result, scores=risk, truth_sha256=sha256(truth.tobytes()).hexdigest())


def score_case(job):
    case, cfg, selected = job
    beginning = perf_counter()
    reference, observed, indices, origins, tasks = structure(case, cfg, blocks="score")
    bank = expanded_bank(reference)
    if [repr(c.node) for c in bank] != [row["program"] for row in selected["bank"]]:
        raise ValueError("frozen bank does not replay")
    # Auxiliary probe features require only the instantaneous values at A/C origins.
    aux_indices = np.r_[origins["fit"], origins["held"]]
    aux_frames = replace(observed, xyz_nm=observed.xyz_nm[np.searchsorted(indices, aux_indices)])
    needed = {i for row in selected["rows"] for arm in row.get("layouts", {}).values() for i, _ in arm if i}
    traces = {}
    for i in sorted(needed):
        row = np.full(indices[-1] + 1, np.nan)
        row[aux_indices] = execute(bank[i - 1].node, aux_frames)
        traces[i] = row
    rows = []
    for (family, task), decision in zip(tasks, selected["rows"], strict=True):
        if (family, task.hash) != (decision["family"], decision["task_hash"]):
            raise ValueError("frozen task does not replay")
        target = np.full(indices[-1] + 1, np.nan)
        target[indices] = execute(task.observable, observed)
        rows.append(score_task(cfg, task, family, target, decision, tuple(c.node.op for c in bank), traces, origins))
    return dict(cluster=case["cluster"], system=case["system"], rows=rows,
                read_frames=len(indices), wall_s=perf_counter() - beginning)


CONTRASTS = (("ADD4", "H3"), ("ADD4", "H4"), ("ADD5", "H5"), ("BUNDLE", "H3"), ("BUNDLE", "H5"),
             ("BUNDLE", "ADD5"), ("BUNDLE", "GREEDY"), ("BUNDLE", "REPLACE"), ("FINITE", "H5"),
             ("BUNDLE", "FINITE"))


def summarize(cfg, records):
    result = {}
    for family in FAMILIES:
        rows = [(record["cluster"], q) for record in records for q in record["rows"] if q["family"] == family]
        outcomes = {}
        for method, baseline in CONTRASTS:
            eligible = [(c, q) for c, q in rows if {method, baseline} <= q.get("scores", {}).keys()]
            if not eligible:
                continue
            observed = equal_clusters((c, (np.mean(q["scores"][method]), np.mean(q["scores"][baseline])))
                                      for c, q in eligible)
            n = len(observed)
            idx = np.random.default_rng(cfg["seed"]).integers(n, size=(cfg["bootstrap_draws"], n))
            sampled = observed[idx].mean(axis=1)
            difference = sampled[:, 0] - sampled[:, 1]
            interval = cfg["main_family_interval"] if (method, baseline) == ("BUNDLE", "H5") else .95
            lower, upper = (1 - interval) / 2, (1 + interval) / 2
            a, b = observed.mean(axis=0)
            coverage = dict(clusters=n, queries=len(eligible), windows=sum(len(q["held"]) for _, q in eligible),
                            positive_windows=sum(q["events"] for _, q in eligible),
                            disjoint_positive_query_windows=sum(q["disjoint_events"] for _, q in eligible),
                            positive_clusters=len({c for c, q in eligible if q["events"]}))
            effect = b * cfg["relative_continuous_effect"] if family in ("T01", "T02") else cfg["brier_effect"]
            if family in ("T01", "T02"):
                evidence = np.quantile(difference + cfg["relative_continuous_effect"] * sampled[:, 1], upper) < 0
            else:
                evidence = np.quantile(difference, upper) < -effect
            enough = n >= cfg["minimum_family_clusters"] and (family in ("T01", "T02") or (
                coverage["positive_clusters"] >= cfg["minimum_event_clusters"] and
                coverage["disjoint_positive_query_windows"] >= cfg["minimum_disjoint_event_windows"]))
            outcomes[f"{method}-{baseline}"] = dict(method=float(a), baseline=float(b), delta=float(a-b),
                interval=interval, ci=np.quantile(difference, [lower, upper]).tolist(), coverage=coverage,
                effect_size=float(effect), covered=bool(enough), clears_effect_on_R1=bool(enough and evidence))
        result[family] = dict(registered_queries=len(rows), registered_clusters=len({c for c, _ in rows}),
                              statuses=dict(Counter(q["status"] for _, q in rows)), contrasts=outcomes)
    return result


def score(workers):
    if SCORES.exists():
        raise FileExistsError(SCORES)
    began = perf_counter()
    cfg, cases = registered()
    frozen = git("rev-parse", f"HEAD:{DECISIONS}")
    if frozen != git("hash-object", str(DECISIONS)) or git("rev-parse", f"HEAD:{CONFIG}") != git("hash-object", str(CONFIG)):
        raise ValueError("commit configuration and decisions before C read")
    selected = native.read_gzip(DECISIONS)
    if selected["config_sha256"] != native.file_hash(CONFIG):
        raise ValueError("wrong frozen decisions")
    jobs = []
    for case, decision in zip(cases, selected["records"], strict=True):
        if (case["system"], case["cluster"], case["xtc"]) != (decision["system"], decision["cluster"], decision["xtc"]):
            raise ValueError("frozen R1 roster no longer replays")
        jobs.append((case, cfg, decision))
    records = parallel(score_case, jobs, workers)
    times = dict(select_wall_s=selected["wall_s"], score_wall_s=perf_counter() - began,
                 select_worker_s=sum(row["wall_s"] for row in selected["records"]),
                 score_worker_s=sum(row["wall_s"] for row in records))
    native.writez(SCORES, dict(decisions_sha256=native.file_hash(DECISIONS), records=records))
    native.coverage._write(SUMMARY, dict(decisions_git_blob=frozen, decisions_sha256=native.file_hash(DECISIONS),
                                       scores_sha256=native.file_hash(SCORES), time=times, workers=workers,
                                       families=summarize(cfg, records)))


def audit():
    cfg, cases = registered()
    chosen = native.read_gzip(DECISIONS)
    scored = native.read_gzip(SCORES)
    earlier = native.read_gzip(PREVIOUS / SCORES.name)
    archived = native.read(SUMMARY)
    if (archived["families"] != summarize(cfg, scored["records"])
            or native.file_hash(SCORES) != archived["scores_sha256"]
            or native.file_hash(DECISIONS) != scored["decisions_sha256"]):
        raise ValueError("aggregate or archival hash does not replay")
    checks = Counter()
    coverage = defaultdict(lambda: defaultdict(set))
    for decision, held, prior in zip(chosen["records"], scored["records"], earlier["records"], strict=True):
        if not decision["cluster"] == held["cluster"] == prior["cluster"]:
            raise ValueError("changed cluster order")
        for row, result, old in zip(decision["rows"], held["rows"], prior["rows"], strict=True):
            if (row["family"], row["task_hash"]) != (result["family"], result["task_hash"]):
                raise ValueError("changed task order or identity")
            if row["family"] != "T03":
                if result != old:
                    raise ValueError("T03 budget amendment changed another task's score")
                checks["non_t03_exact_query_parity"] += 1
            if row["status"] != "selected":
                continue
            arms = row["layouts"]
            for arm, members in arms.items():
                if sum(h for _, h in members) * 8 != cfg["storage"].get(arm, 40):
                    raise ValueError("wrong dynamic bytes")
                if len({i for i, _ in members}) != len(members) or any(i-1 not in row["candidates"] for i, _ in members if i):
                    raise ValueError("duplicate or inadmissible auxiliary index")
                if arm in result.get("scores", {}) and len(result["scores"][arm]) != len(result["held"]):
                    raise ValueError("unpaired origin")
                checks["layouts"] += 1
            for arm, risks in (("ADD4", "ADD4_risk"), ("ADD5", "ADD5_risk")):
                winner = row["candidates"][int(np.argmin(row[risks]))] + 1
                if arms[arm][-1][0] != winner:
                    raise ValueError("ADD does not use the B-block optimum")
            if "BUNDLE" in arms:
                pair = row["pair_candidates"][int(np.argmin(row["pair_risk"]))]
                if [i - 1 for i, _ in arms["BUNDLE"][1:]] != pair:
                    raise ValueError("BUNDLE does not use the B-block optimum")
            if "REPLACE" in arms:
                kinds = lambda name: sorted(decision["bank"][i-1]["op"] for i, _ in arms[name][1:])
                if kinds("BUNDLE") != kinds("REPLACE") or set(map(tuple, arms["BUNDLE"][1:])) & set(map(tuple, arms["REPLACE"][1:])):
                    raise ValueError("REPLACE did not preserve operators and replace both bindings")
            if result.get("scores"):
                checks["scored_queries"] += 1
                for key, vals in result["scores"].items():
                    if not np.isfinite(vals).all():
                        raise ValueError(f"nonfinite held risk in {key}")
                coverage[row["family"]][held["cluster"]].update(result["held"])
    replay = []
    for i in (0, len(cases)//2, len(cases)-1):
        old_choice, old_result = chosen["records"][i], scored["records"][i]
        fresh = select_case((cases[i], cfg))
        for a, b in zip(fresh["rows"], old_choice["rows"], strict=True):
            if a["status"] == "selected":
                a["layouts"]["FINITE"] = b["layouts"]["FINITE"]
                a["finite_rule"] = b["finite_rule"]
                a["finite_fallback"] = b["finite_fallback"]
            if a != b:
                raise ValueError("native A/B selection did not replay")
        fresh_score = score_case((cases[i], cfg, fresh))
        if fresh_score["rows"] != old_result["rows"]:
            raise ValueError("raw native A/C scores did not replay")
        replay.append(dict(cluster=old_choice["cluster"], tasks=len(old_choice["rows"]),
                           held_task_windows=sum(len(q["held"]) for q in fresh_score["rows"] if q.get("scores"))))
    native.coverage._write(AUDIT, dict(checks=checks, raw_native_replay=replay, finite_by_fold=chosen["finite_by_fold"],
                     distinct_cluster_origins={family: sum(map(len, clusters.values())) for family, clusters in coverage.items()}))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "select", "score", "audit"))
    cli.add_argument("--workers", type=int, default=12)
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "audit":
        audit()
    else:
        {"select": select, "score": score}[args.stage](args.workers)
