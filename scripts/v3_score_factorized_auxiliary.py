"""Run two-family native representation and free-rollout tests of factorized ADD."""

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
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from prism.v2 import atlas
from prism.v2.labels import circular_initial_core, label_future
from prism.v2.relational_dynamics import generate_paths
from prism.v2.taskspec import parse_task
from prism.v3 import factorized_auxiliary as factor
from prism.v3.conditional_aux_event_probe import event_features
from prism.v3.t03_critics import fit_probe, forecast_cdf, path_summary, predict_probe, scored_cdf
from scripts import v3_atlas_conditional_auxiliary as parent
from scripts import v3_atlas_conditional_auxiliary_t04 as contacts
from scripts import v3_fit_factorized_auxiliary as experiment
from scripts.v2_benchmark_atlas_second_add import read_gzip
from scripts.v2_train_open_relational_projector import writez

DEST = experiment.DEST
REPRESENTATION = DEST / "representation_fit.json"
FORECAST = DEST / "forecast.json.gz"
ARMS = ("target3", "target4", "factorized", "fixed_type", "region_nearest", "region_swapped",
        "pooled", "blind", "finite_search", "legacy_attention")


def install(cfg, scoring=False):
    global REGION, TYPE, FIXED, PROBES
    parent.install(cfg, fit=True)
    saved = parent.base.read(experiment.MODEL)
    if saved["config_sha256"] != parent.base.file_hash(experiment.CONFIG):
        raise ValueError("wrong frozen factorized policy")
    REGION = {mode: {kind: experiment.restore(row) for kind, row in weights["regions"].items()}
              for mode, weights in saved["models"].items()}
    TYPE = {mode: experiment.restore(weights["operator"]) for mode, weights in saved["models"].items()}
    FIXED = saved["models"]["attention"]["fixed_order"]
    if scoring:
        state = parent.base.read(REPRESENTATION)
        if state["policy_sha256"] != parent.base.file_hash(experiment.MODEL):
            raise ValueError("wrong representation checkpoint")
        PROBES = state["models"]


def read_case(case, t03_sites, *, training=False):
    root = parent.deploy.source_root()
    if training:
        replica, stride = parent.base.kernel.geometry(root, case)
        permit = atlas.build_structure(replica, np.arange(0, replica.n_frames, stride))
        reference = replace(permit, xyz_nm=md.load_pdb(str(root / case["pdb"])).xyz.astype(float))
        indices = np.arange(permit.n_frames)
        origins = parent.coverage.window_origins(len(indices), 21, 50)
    else:
        reference = contacts.native.static_structure(case)
        cfg = parent.base.read(contacts.CONFIG)
        permit, indices, origins = contacts.read_permitted(case, reference, cfg["clock"])
    tasks = [("T03", parse_task(parent.base.rotamer_dsl(query))) for query in t03_sites]
    tasks.extend(("T04", parse_task(q["task"])) for q in case["queries"] if q["family"] == "T04")
    if any(task.protocol.history_frames != 21 or task.horizon_frames != 50
           or not np.isclose(task.protocol.stride_ns, .1) for _, task in tasks):
        raise ValueError("mixed-family task clocks disagree")
    return reference, permit, indices, origins, tasks


def matched_task_indices(tasks):
    same = contacts.swap_indices([t for family, t in tasks if family == "T04"])
    return [1, 0, *(2 + j for j in same)]


def features_of(family, state, basin, direction):
    kinds, retained = state["operator"], state["retained"]
    if family == "T03":
        return event_features(kinds, retained, basin)
    return factor.contact_probe_features(kinds, retained, direction)


def select(kinds, frozen, per_query, opposite, family):
    matrix, eligible = per_query
    offers, selected, type_scores = {}, {}, {}
    for mode in experiment.MODES:
        offers[mode] = factor.propose_regions(matrix[mode], kinds, eligible, REGION[mode])
        chosen, candidate, type_scores[mode] = factor.select_operator(matrix[mode], offers[mode], TYPE[mode])
        selected[mode] = candidate.candidate
        if mode == "attention":
            operator = chosen
    same_kind = eligible & (np.asarray(kinds) == operator)
    distance = frozen[1][:, 7]
    nearest = int(np.argmin(np.where(same_kind, distance, np.inf)))
    swap = factor.propose_regions(opposite[0]["attention"], kinds, same_kind, REGION["attention"])
    _, rules = parent.rule_choices(kinds, frozen[1], eligible, parent.CFG["near_nm"])
    fixed_kind = next(kind for kind in FIXED[family] if kind in offers["attention"])
    old = parent.RANKERS["attention"].predict(matrix["attention"])
    arms = dict(target3=None, target4=None, factorized=selected["attention"],
                fixed_type=offers["attention"][fixed_kind].candidate, region_nearest=nearest,
                region_swapped=swap[operator].candidate, pooled=selected["pooled"], blind=selected["blind"],
                finite_search=rules[parent.FINITE[family]],
                legacy_attention=int(np.argmax(np.where(eligible, old, -np.inf))))
    evidence = dict(scores=type_scores["attention"],
        offers={k: dict(candidate=v.candidate, rank_gap=v.margin) for k, v in offers["attention"].items()})
    return arms, evidence


def describe_layout(arm, other, task, reference, target, target_ref, candidates, subset, refs):
    retained = parent.aux.hold_layout(target, None if other is None else subset[other],
                                      extended=arm == "target4")
    nodes = (task.observable,) if other is None else (task.observable, candidates[other].node)
    anchors = (target_ref,) if other is None else (target_ref, float(refs[other]))
    encoded = json.dumps([repr(node) for node in nodes], separators=(",", ":")).encode()
    return dict(operator=tuple(node.op for node in nodes), retained=[v.tolist() for v in retained],
        retained_bytes=sum(v.nbytes for v in retained), references=list(anchors),
        atom_addresses=[parent.atom_snapshot(node, reference) for node in nodes],
        candidate=other, mapping_sha256=sha256(encoded).hexdigest(), program_text_bytes=len(encoded))


def case_layouts(case, sites, *, training=False):
    started = perf_counter()
    reference, permitted, indices, origins, tasks = read_case(case, sites, training=training)
    candidates, kinds, values, refs, targets = parent.physical_tables(reference, permitted, tasks)
    context = parent.static_context(reference, tasks, candidates, kinds)
    swapped = matched_task_indices(tasks)
    rows = []
    for origin in origins:
        take = np.searchsorted(indices, np.arange(origin-20, origin+1))
        subset = values[:, take]
        per_query = [parent.features(task, values_at[take], subset, kinds, refs, ctx)
                     for (_, task), (values_at, _), ctx in zip(tasks, targets, context, strict=True)]
        for i, ((family, task), (values_at, target_reference), ctx) in enumerate(zip(tasks, targets, context, strict=True)):
            target = values_at[take]
            direction = task.prediction.direction
            basin = circular_initial_core(task, target) if family == "T03" else None
            if (family == "T03" and basin is None) or (family == "T04" and not contacts.eligible_prefix(task, target)):
                continue
            choices, evidence = select(kinds, ctx, per_query[i], per_query[swapped[i]], family)
            arms = {arm: describe_layout(arm, index, task, reference, target, target_reference, candidates, subset, refs)
                    for arm, index in choices.items()}
            identity = {k: case[k] for k in ("system", "cluster", "track", "replica")}
            record = dict(**identity, origin=origin, query=task.id, family=family,
                          task_sha256=task.hash, basin=basin, direction=direction, arms=arms, evidence=evidence)
            if training:
                truth = label_future(task, values_at, origin)
                onset = truth.event_frame - origin if truth.event else 50
                record = dict(family=family, onset=onset,
                              features={arm: features_of(family, state, basin, direction) for arm, state in arms.items()})
            rows.append((record, task))
    return rows, perf_counter() - started


def train_case(case):
    native = parent.base.rotamer.native_queries(parent.deploy.source_root(), case)
    rows, elapsed = case_layouts(case, native, training=True)
    return [row for row, _ in rows], elapsed


def train_representation(workers):
    experiment.registered()
    cfg, roster = parent.registered()
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=install, initargs=(cfg,)) as pool:
        parts = list(pool.map(train_case, roster["train"]))
    families = defaultdict(list)
    for rows, _ in parts:
        for row in rows:
            families[row["family"]].append(row)
    models = {}
    for family, rows in families.items():
        models[family] = {}
        timings = [row["onset"] for row in rows]
        for arm in ARMS:
            x = np.stack([row["features"][arm] for row in rows])
            if family == "T03":
                models[family][arm] = fit_probe(x, timings)
            else:
                model = LogisticRegression(C=.1, max_iter=1000, tol=1e-5)
                model.fit(x, np.asarray(timings) < 50)
                models[family][arm] = dict(coef=model.coef_[0].tolist(), intercept=float(model.intercept_[0]))
    parent.coverage._write(REPRESENTATION, dict(policy_sha256=parent.base.file_hash(experiment.MODEL), models=models,
        windows={k: len(rows) for k, rows in families.items()}, clusters=len(parts),
        wall_seconds=perf_counter()-start, worker_seconds=sum(t for _, t in parts), failures=[]))
    print("R1-only representation probe", {k: len(rows) for k, rows in families.items()}, flush=True)


def forecast_case(argument):
    case, sites = argument
    started = perf_counter()
    rows, preparation = case_layouts(case, sites)
    batches = defaultdict(list)
    for row, task in rows:
        family = row["family"]
        for arm, state in row["arms"].items():
            model = PROBES[family][arm]
            features = features_of(family, state, row["basin"], row["direction"])
            if family == "T03":
                score = predict_probe(model, features[None])[0].tolist()
            else:
                score = float(expit(features @ model["coef"] + model["intercept"]))
            state.update(representation=score, cdf=[], path_sha256=[], core_change=[])
            batches[(arm, state["operator"])].append((row, task, state))
    for (arm, kinds), batch in batches.items():
        histories = [np.stack([entry[2]["retained"][i] for entry in batch]) for i in range(len(kinds))]
        references = [np.array([entry[2]["references"][i] for entry in batch]) for i in range(len(kinds))]
        for seed in parent.CFG["seeds"]:
            draws = parent.CFG["draws"]
            noise = np.stack([np.random.default_rng(parent.seed_for(*parent.key(entry[0]), seed))
                              .standard_normal((draws, 50, 2))[..., :len(kinds)] for entry in batch])
            sampled = generate_paths(parent.DYNAMICS, kinds, histories, references, innovations=noise)
            for (row, task, state), path in zip(batch, sampled, strict=True):
                target = path[..., 0]
                if row["family"] == "T03":
                    curve = forecast_cdf(target, row["basin"])
                    state["core_change"].append(path_summary(target)["core_transition_fraction"])
                else:
                    curve = contacts.event_cdf(task, target)
                state["cdf"].append(curve.tolist())
                state["path_sha256"].append(sha256(path.tobytes()).hexdigest())
    return [row for row, _ in rows], preparation, perf_counter()-started


def forecast(workers):
    cfg = experiment.registered()
    previous, roster = parent.registered()
    bank = {(c["track"],c["system"],c["replica"]): c["queries"]
            for c in parent.base.read(parent.SITE_REGISTRY)["cases"] if c["track"] != "train"}
    arguments = ((case, bank[case["track"],case["system"],case["replica"]]) for case in roster["development"])
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=install, initargs=(previous, True)) as pool:
        parts = list(pool.map(forecast_case, arguments))
    rows = [item for batch, _, _ in parts for item in batch]
    sizes = Counter(row["family"] for row in rows)
    if len({parent.key(r) for r in rows}) != len(rows) or sizes != cfg["held_counts"]:
        raise ValueError(f"conditional layout forecast lost registered eligibility {sizes}")
    if FORECAST.exists():
        raise FileExistsError(FORECAST)
    writez(FORECAST, dict(rows=rows, configuration_sha256=parent.base.file_hash(experiment.CONFIG),
        representation_sha256=parent.base.file_hash(REPRESENTATION),
        policy_sha256=parent.base.file_hash(experiment.MODEL), failures=[],
        forecast_wall_seconds=perf_counter()-start, worker_seconds=sum(t for _, _, t in parts),
        preparation_worker_seconds=sum(t for _,t,_ in parts)))
    parent.coverage._write(DEST / "seal.json", dict(forecast_sha256=parent.base.file_hash(FORECAST), by_family=sizes))
    print("sealed", dict(sizes), "windows across", len(ARMS), "arms", flush=True)


def read_outcomes(cfg):
    if cfg["outcomes"]["T03"] != parent.base.file_hash(parent.LABELS):
        raise ValueError("original T03 labels changed")
    known = {parent.key(row): row["event_lead"] for row in read_gzip(parent.LABELS)["rows"]}
    contact_cfg = contacts.registered()
    if contact_cfg["outcomes_git_blobs"] != cfg["outcomes"]["T04"]:
        raise ValueError("wrong T04 archive")
    contacts_known, _, _ = contacts.locked_labels(contact_cfg)
    if set(known) & contacts_known.keys():
        raise ValueError("native task identities overlap")
    return known | {key: value[0] for key, value in contacts_known.items()}


def native_loss(family, data, onset):
    cdf = np.asarray(data["cdf"])
    if cdf.shape != (3, 49) or not np.isfinite(cdf).all():
        raise ValueError("native task needs three valid 49-point CDFs")
    if (np.diff(cdf, axis=-1) < -1e-12).any() or (cdf < 0).any() or (cdf > 1).any():
        raise ValueError("invalid monotone CDF")
    if family == "T03":
        roll = scored_cdf(cdf, onset).mean()
        represented = scored_cdf(np.asarray(data["representation"])[None], onset)[0]
    else:
        roll = np.mean((cdf[:, -1] - (onset is not None))**2)
        represented = (data["representation"] - (onset is not None))**2
    return [float(roll), float(represented)]


def aggregate(groups, seed):
    output = defaultdict(dict)
    for (family, track), clusters in groups.items():
        risks = {arm: np.array([np.mean([r["scores"][arm] for r in rows], axis=0) for rows in clusters.values()])
                 for arm in ARMS}
        bootstrap = np.random.default_rng(seed).integers(len(clusters), size=(5000, len(clusters)))
        delta = {arm: risks["factorized"] - risks[arm] for arm in ARMS if arm != "factorized"}
        raw = [r for rows in clusters.values() for r in rows]
        picked = Counter(row["operator"] for row in raw)
        output[family][track] = dict(
            windows=len(raw), clusters=len(clusters), events=sum(row["onset"] is not None for row in raw),
            scores={arm: value.mean(axis=0).tolist() for arm, value in risks.items()},
            factorized_minus={arm: dict(delta=value.mean(axis=0).tolist(),
                                       ci95=np.quantile(value[bootstrap].mean(axis=1), [.025,.975], axis=0).T.tolist())
                              for arm, value in delta.items()},
            identical_binding={arm: sum(r["same_binding"][arm] for r in raw) for arm in ARMS},
            factorized_operator=picked,
            legacy_operator=Counter(row["legacy_operator"] for row in raw),
        )
    return output


def score():
    cfg = experiment.registered()
    seal = DEST / "seal.json"
    for path in (FORECAST, seal):
        if contacts.git_blob(path) != subprocess.check_output(["git", "hash-object", str(path)], text=True).strip():
            raise ValueError("commit the sealed forecasts before opening held outcomes")
    source = read_gzip(FORECAST)
    if (source["representation_sha256"] != parent.base.file_hash(REPRESENTATION)
            or source["configuration_sha256"] != parent.base.file_hash(experiment.CONFIG)
            or source["policy_sha256"] != parent.base.file_hash(experiment.MODEL)
            or parent.base.read(seal)["forecast_sha256"] != parent.base.file_hash(FORECAST)):
        raise ValueError("sealed checkpoint or forecasts changed")
    known = read_outcomes(cfg)
    if set(known) != {parent.key(row) for row in source["rows"]}:
        raise ValueError("held reference eligibility differs from sealed forecasts")
    rows, groups = [], defaultdict(lambda: defaultdict(list))
    for row in source["rows"]:
        identity = parent.key(row)
        onset = known[identity]
        arms = row["arms"]
        h3 = arms["target3"]["retained"][0]
        if any(entry["retained"][0][-3:] != h3 or entry["retained_bytes"] != (24 if arm == "target3" else 32)
               for arm, entry in arms.items()):
            raise ValueError("target or actual numerical retention differs")
        selected = arms["factorized"]["mapping_sha256"]
        current = dict(identity=identity, family=row["family"], cluster=row["cluster"], onset=onset,
            scores={arm: native_loss(row["family"], data, onset) for arm, data in arms.items()},
            same_binding={arm: data["mapping_sha256"] == selected for arm, data in arms.items()},
            operator=arms["factorized"]["operator"][1], legacy_operator=arms["legacy_attention"]["operator"][1])
        rows.append(current)
        groups[current["family"], row["track"]][row["cluster"]].append(current)
    output = DEST / "scores.json.gz"
    if output.exists():
        raise FileExistsError(output)
    writez(output, rows)
    report = aggregate(groups, cfg["seed"])
    parent.coverage._write(DEST / "summary.json", dict(results=report, axes=["rollout", "representation"],
        forecast_sha256=parent.base.file_hash(FORECAST), score_sha256=parent.base.file_hash(output),
        windows=len(rows), failures=[]))
    for family, tracks in report.items():
        for track, values in tracks.items():
            print(family, track, values["windows"], values["scores"]["factorized"],
                  values["factorized_operator"], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("representation", "forecast", "score"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "score":
        score()
    else:
        {"representation": train_representation, "forecast": forecast}[args.stage](args.workers)
