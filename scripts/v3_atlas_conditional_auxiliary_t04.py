"""Replay frozen conditional ADD on the independent ATLAS T04 benchmark."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import traceback

import mdtraj as md
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from prism.v2.labels import in_state
from prism.v2.taskspec import parse_task
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v3_atlas_conditional_auxiliary as parent
from scripts import v3_score_t03_critics as native
from scripts.v2_benchmark_atlas_second_add import read_gzip
from scripts.v2_train_open_relational_projector import writez

DEST = parent.DEST.with_name("atlas_v3_conditional_auxiliary_t04_v1")
CONFIG = DEST / "config.json"
FORECAST = DEST / "forecast.json.gz"
SEAL = DEST / "seal.json"
SCORES = DEST / "scores.json.gz"
SUMMARY = DEST / "summary.json"
R3_CONFIG = DEST.with_name("projector_atlas_r3_v1.config.json")
R3_LABELS = DEST.with_name("projector_atlas_r3_v1.coverage.json")
R3_CONTROLS = DEST.with_name("projector_atlas_r3_scored_v1.raw.json.gz")
PREVIOUS_CONTROLS = DEST.with_name("contact_memory_atlas_v1.raw.json.gz")
EXPECTED = {"validation_protein": 2297, "validation_replica": 1323, "validation_replica_3": 1323}
CASE_FIELDS = ("system", "cluster", "track", "replica")
DIGEST = parent.base.file_hash


def eligible_prefix(task, prefix):
    observed = np.asarray(prefix)
    if observed.shape != (task.protocol.history_frames,) or not np.isfinite(observed).all():
        raise ValueError("expected exactly the registered finite observed prefix")
    pred = task.prediction
    if pred.type != "first_passage" or task.dwell_frames > len(observed):
        raise ValueError("expected the registered distance passage task")
    opposite = {"above": "below", "below": "above"}[pred.direction]
    return bool(in_state(observed[-task.dwell_frames:], pred.threshold, opposite).all())


def event_cdf(task, paths):
    distance = np.asarray(paths)
    if distance.ndim != 2 or distance.shape[1] != task.horizon_frames or not np.isfinite(distance).all():
        raise ValueError("expected complete generated distance trajectories")
    pred = task.prediction
    states = in_state(distance, pred.threshold, pred.direction)
    onsets = sliding_window_view(states, task.dwell_frames, axis=-1).all(axis=-1)
    return np.logical_or.accumulate(onsets, axis=-1).mean(axis=0)


def swap_indices(tasks):
    choices = []
    for i, own in enumerate(tasks):
        alternate = next((j % len(tasks) for j in range(i + 1, i + len(tasks))
                          if tasks[j % len(tasks)].prediction.direction == own.prediction.direction
                          and tasks[j % len(tasks)].observable != own.observable), None)
        if alternate is None:
            raise ValueError("same-direction alternate contact is missing")
        choices.append(alternate)
    return choices


def cohorts():
    _, parent_roster = parent.registered()
    rows = [row for row in parent.base.read(controls.FROZEN_CONFIG)["cases"] if row["track"] != "train"]
    rows += parent.base.read(R3_CONFIG)["cases"]
    tags = {tuple(row[key] for key in CASE_FIELDS) for row in rows}
    training = parent_roster["train"]
    if len(rows) != 111 or tags != {tuple(row[key] for key in CASE_FIELDS) for row in parent_roster["development"]}:
        raise ValueError("T04 cohorts disagree with frozen 120-R1 model")
    for role, code in (("validation_protein", 1), ("validation_replica", 2), ("validation_replica_3", 3)):
        if any(row["replica"] != code for row in rows if row["track"] == role):
            raise ValueError("unexpected independent replica")
    if any(row["xtc"] in {r["xtc"] for r in training} for row in rows):
        raise ValueError("held trajectory duplicated in R1")
    if {row["cluster"] for row in rows if row["track"] == "validation_protein"} & {r["cluster"] for r in training}:
        raise ValueError("unseen T04 training cluster leakage")
    return rows


def git_blob(path, tree="HEAD"):
    return subprocess.check_output(["git", "rev-parse", f"{tree}:{path}"], text=True).strip()


def freeze():
    base, _ = parent.registered()
    cohort = cohorts()
    files = [Path(__file__), Path(parent.__file__), Path(native.__file__), controls.FROZEN_CONFIG, R3_CONFIG,
             parent.CONFIG, parent.DEST / "fit.json", parent.DEST / "dynamics.json",
             Path("prism/v2/labels.py"), Path("prism/v2/relational_dynamics.py")]
    archives = (controls.FROZEN_RAW, R3_LABELS, PREVIOUS_CONTROLS, R3_CONTROLS)
    parent.coverage._write(CONFIG, dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        snapshot={str(p.resolve().relative_to(Path.cwd())): DIGEST(p) for p in files},
        outcomes_git_blobs={str(p.relative_to(Path.cwd()) if p.is_absolute() else p): git_blob(
            p.relative_to(Path.cwd()) if p.is_absolute() else p) for p in archives},
        native_coverage_sha256=controls.FROZEN_RAW_HASH,
        cases={track: sum(c["track"] == track for c in cohort) for track in EXPECTED}, eligible_windows=EXPECTED,
        arms=parent.ARMS, seeds=base["seeds"], draws=base["draws"], bootstrap_seed=base["seed"],
        bootstrap_draws=5000, material_brier=.01, fit_commit="2efbf3f",
        condition="Sealed joint T03/T04 rankers and dynamics reused at 300 K. No refit, recalibration, or selection from development.",
        read_rule="Read only observed native frames for each registered 21-frame prefix. Last two frames must be strictly on the opposite side. No future coordinate read.",
        clock=dict(native_stride_ps=10, grid_stride_ns=.1, observed_frames=21, horizon_frames=50, dwell_frames=2),
        arms_rule="Matched H3+H1 attention/pooled/blind/typed finite/nearest/direction-preserving wrong region, against identical target H3 (24 bytes) and H4 (32 bytes). Swap is the next registered query with the same direction and a different contact region, preserving the selected auxiliary operator.",
        evaluation="Commit forecast and SHA seal before opening the native label/old score archives. Terminal 5 ns Brier is primary (three seed scores per window). Retain 49-lead CDF, curves and cost separately. Report independent R2/R3 and unseen R1 separately, no confirmation/test.",
    ))


def registered():
    cfg = parent.base.read(CONFIG)
    if any(DIGEST(Path(p)) != digest for p, digest in cfg["snapshot"].items()):
        raise ValueError("changed T04 frozen experiment source")
    return cfg


def read_permitted(case, reference, clock):
    path = parent.deploy.source_root() / case["xtc"]
    if parent.coverage._tag(path) != case["xtc_stat"]:
        raise ValueError("changed frozen development trajectory")
    stride = round(clock["grid_stride_ns"] * 1000 / clock["native_stride_ps"])
    pieces, indices = [], []
    width, horizon = clock["observed_frames"], clock["horizon_frames"]
    with md.open(str(path)) as reader:
        origins = list(parent.coverage.window_origins((len(reader)-1)//stride+1, width, horizon))
        for origin in origins:
            prefix = np.arange(origin + 1 - width, origin + 1)
            reader.seek(int(prefix[0] * stride))
            xyz, times, _, _ = reader.read(n_frames=width, stride=stride)
            if xyz.shape != (width, reference.n_atoms, 3) or not np.allclose(
                    times.astype(float)/1000., prefix*clock["grid_stride_ns"], rtol=0, atol=1e-6):
                raise ValueError("registered prefix native times disagree")
            pieces.append(xyz.astype(float))
            indices.append(prefix)
    if parent.coverage._tag(path) != case["xtc_stat"]:
        raise ValueError("changed development source after prefix reading")
    return replace(reference, xyz_nm=np.concatenate(pieces)), np.concatenate(indices), origins


def forecast_case(argument):
    case, cfg = argument
    tick = perf_counter()
    reference = native.static_structure(case)
    permitted, indices, origins = read_permitted(case, reference, cfg["clock"])
    tasks = [("T04", parse_task(q["task"])) for q in case["queries"] if q["family"] == "T04"]
    swap = swap_indices([t for _, t in tasks])
    bank, kinds, values, references, targets = parent.physical_tables(reference, permitted, tasks)
    context = parent.static_context(reference, tasks, bank, kinds)
    rules = [parent.rule_choices(kinds, c[1], c[2], parent.CFG["near_nm"]) for c in context]
    records, batches = [], defaultdict(list)
    operators = np.asarray(kinds)
    width, horizon = cfg["clock"]["observed_frames"], cfg["clock"]["horizon_frames"]
    for origin in origins:
        prefix = np.searchsorted(indices, np.arange(origin + 1 - width, origin + 1))
        observed = values[:, prefix]
        prediction = []
        for (_, task), (target, _), ctx in zip(tasks, targets, context, strict=True):
            feat, _ = parent.features(task, target[prefix], observed, kinds, references, ctx)
            prediction.append({m: parent.RANKERS[m].predict(x) for m, x in feat.items()})
        for i, ((_, task), (target, target_ref), ctx) in enumerate(zip(tasks, targets, context, strict=True)):
            history = target[prefix]
            if not eligible_prefix(task, history):
                continue
            enabled = ctx[2]
            chosen = {mode: int(np.argmax(np.where(enabled, prediction[i][mode], -np.inf))) for mode in parent.MODES}
            chosen["nearest"], candidates = rules[i]
            chosen["finite_search"] = candidates[parent.FINITE["T04"]]
            same_op = enabled & (operators == kinds[chosen["attention"]])
            chosen["swapped_region"] = int(np.argmax(np.where(same_op, prediction[swap[i]]["attention"], -np.inf)))
            row = dict(**{k: case[k] for k in CASE_FIELDS}, origin=origin, query=task.id, task_sha256=task.hash,
                       direction=task.prediction.direction, swapped_query=tasks[swap[i]][1].id, arms={})
            records.append(row)
            for arm, index in {"target3": None, "target4": None, **chosen}.items():
                physical = parent.aux.hold_layout(history, None if index is None else observed[index],
                                                  extended=arm == "target4")
                nodes = (task.observable,) if index is None else (task.observable, bank[index].node)
                types = tuple(node.op for node in nodes)
                refs = (target_ref,) if index is None else (target_ref, references[index])
                row["arms"][arm] = dict(physical_history=[h.tolist() for h in physical],
                    retained_bytes=sum(h.nbytes for h in physical), operator=types,
                    atom_addresses=[parent.atom_snapshot(n, reference) for n in nodes],
                    mapping_sha256=sha256(json.dumps([repr(n) for n in nodes]).encode()).hexdigest(),
                    cdf=[], path_sha256=[], distance_metrics=[])
                batches[arm, types].append((row, task, physical, refs))
    costs = {}
    for (arm, types), data in batches.items():
        begin = perf_counter()
        observed = [np.stack([x[2][i] for x in data]) for i in range(len(types))]
        static = [np.array([x[3][i] for x in data]) for i in range(len(types))]
        for seed in cfg["seeds"]:
            noise = np.stack([np.random.default_rng(parent.seed_for(*parent.key(row), seed))
                              .standard_normal((cfg["draws"], horizon, 2))[..., :len(types)]
                              for row, *_ in data])
            all_paths = parent.generate_paths(parent.DYNAMICS, types, observed, static, innovations=noise)
            for (row, task, _, _), paths in zip(data, all_paths, strict=True):
                target = paths[..., 0]
                result = row["arms"][arm]
                result["cdf"].append(event_cdf(task, target).tolist())
                result["path_sha256"].append(sha256(paths.tobytes()).hexdigest())
                result["distance_metrics"].append([float(target.mean()), float(np.abs(np.diff(target)).mean()),
                                                    float(np.mean(target < task.prediction.threshold))])
        costs[arm] = costs.get(arm, 0.) + perf_counter() - begin
    return records, costs, perf_counter() - tick


def forecast(workers):
    if FORECAST.exists() or SEAL.exists():
        raise FileExistsError(FORECAST)
    cfg = registered()
    checkpoint, _ = parent.registered()
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=parent.install, initargs=(checkpoint, True)) as pool:
        parts = list(pool.map(forecast_case, ((case, cfg) for case in cohorts())))
    rows = [row for entries, _, _ in parts for row in entries]
    counts = Counter(r["track"] for r in rows)
    if counts != cfg["eligible_windows"] or len({parent.key(r) for r in rows}) != len(rows):
        raise ValueError(f"registered T04 eligibility count differs {counts}")
    writez(FORECAST, dict(rows=rows, config_sha256=DIGEST(CONFIG),
        fit_sha256=DIGEST(parent.DEST / "fit.json"), elapsed_s=perf_counter()-start, worker_seconds=sum(p[2] for p in parts),
        arm_worker_seconds={arm: sum(p[1].get(arm, 0.) for p in parts) for arm in cfg["arms"]}, failures=[]))
    parent.coverage._write(SEAL, dict(config_sha256=DIGEST(CONFIG), forecast_sha256=DIGEST(FORECAST), windows=len(rows)))
    print("sealed T04 prefixes and rollouts", counts, DIGEST(FORECAST), flush=True)


def locked_labels(cfg):
    verified = {}
    for name, blob in cfg["outcomes_git_blobs"].items():
        candidate = subprocess.check_output(["git", "hash-object", name], text=True).strip()
        if candidate != blob:
            raise ValueError(f"changed registered outcome/strong comparator {name}")
        verified[name] = DIGEST(Path(name))
    if DIGEST(controls.FROZEN_RAW) != cfg["native_coverage_sha256"]:
        raise ValueError("native coverage SHA moved")
    references = {}
    for archive in (controls.FROZEN_RAW, R3_LABELS):
        for record in parent.base.read(archive)["rows"]:
            if record["track"] not in EXPECTED:
                continue
            for query in record["queries"]:
                if query["family"] != "T04":
                    continue
                for w in query["risk_windows"]:
                    row = dict(**{k: record[k] for k in CASE_FIELDS}, query=query["task_id"], origin=w["start"])
                    references[parent.key(row)] = (w["event_lead"], query["kind"], row["cluster"])
    previous = read_gzip(PREVIOUS_CONTROLS)
    r3 = read_gzip(R3_CONTROLS)["rows"]
    controls_by_key = {parent.key(row): row for row in previous + r3 if row["family"] == "T04"}
    if set(references) != set(controls_by_key):
        raise ValueError("strong archived comparator and registered native label sets differ")
    return references, controls_by_key, verified


def aggregate(rows, cfg):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["track"]][row["cluster"]].append(row)
    out = {}
    arms = tuple(cfg["arms"]) + ("archived_direct_hgb", "archived_var", "archived_no_transition")
    for role, clusters in groups.items():
        draws = np.random.default_rng(cfg["bootstrap_seed"]).integers(
            len(clusters), size=(cfg["bootstrap_draws"], len(clusters)))
        flat = [r for group in clusters.values() for r in group]

        def grouped_value(field, key):
            return np.array([np.mean([r[field][key] for r in group], axis=0) for group in clusters.values()])

        scores = {arm: grouped_value("scores", arm) for arm in arms}
        means = {arm: value.mean() for arm, value in scores.items()}
        attention = scores["attention"].mean(axis=-1)
        contrasts = {}
        for arm, value in scores.items():
            delta = attention - value.mean(axis=-1)
            contrasts[arm] = dict(delta=float(delta.mean()), ci95=np.quantile(
                delta[draws].mean(axis=-1), [.025, .975]).tolist())
        curve = {arm: grouped_value("curve", arm).mean(axis=0).tolist() for arm in cfg["arms"]}
        direction = {}
        for kind in ("formation", "break"):
            windows = [[r for r in group if r["direction"] == kind] for group in clusters.values()]
            windows = [w for w in windows if w]
            direction[kind] = dict(windows=sum(map(len, windows)), hits=sum(
                r["onset"] is not None for w in windows for r in w),
                brier={arm: float(np.mean([np.mean([r["scores"][arm] for r in w]) for w in windows]))
                       for arm in arms})
        out[role] = dict(windows=len(flat), clusters=len(clusters), events=sum(r["onset"] is not None for r in flat),
            means={arm: float(v) for arm, v in means.items()}, attention_minus=contrasts,
            seeds={arm: scores[arm].mean(axis=0).tolist() for arm in cfg["arms"]},
            same_layout_as_attention={arm: sum(r["same"][arm] for r in flat) for arm in cfg["arms"]},
            auxiliary_operator=dict(Counter(r["attention_auxiliary_kind"] for r in flat)),
            calibration={arm: curve[arm][-1] for arm in cfg["arms"]},
            observed_probability=float(np.mean([np.mean([r["onset"] is not None for r in group])
                                                for group in clusters.values()])),
            curve=curve, direction=direction,
            distance_metrics={arm: grouped_value("physical", arm).mean(axis=0).tolist() for arm in cfg["arms"]})
    return out


def score():
    if SCORES.exists() or SUMMARY.exists():
        raise FileExistsError(SCORES)
    cfg = registered()
    for path in (CONFIG, FORECAST, SEAL):
        if subprocess.check_output(["git", "hash-object", str(path)], text=True).strip() != git_blob(path):
            raise ValueError("commit T04 forecasts and seal before scoring")
    seal = parent.base.read(SEAL)
    if (seal["config_sha256"], seal["forecast_sha256"]) != (DIGEST(CONFIG), DIGEST(FORECAST)):
        raise ValueError("forecast seal differs")
    forecasts = read_gzip(FORECAST)
    if forecasts["fit_sha256"] != DIGEST(parent.DEST / "fit.json"):
        raise ValueError("new model fitted before scoring")
    references, archived, checked = locked_labels(cfg)
    if set(references) != {parent.key(r) for r in forecasts["rows"]}:
        raise ValueError("native label and prefix-derived eligible windows disagree")
    start = perf_counter()
    scored = []
    for row in forecasts["rows"]:
        key = parent.key(row)
        onset, kind, cluster = references[key]
        control = archived[key]
        if (kind, cluster) != ({"above": "break", "below": "formation"}[row["direction"]], row["cluster"]):
            raise ValueError("native direction or cluster mismatch")
        if control["event_lead"] != onset:
            raise ValueError("same-window archived labels differ")
        base = row["arms"]["target3"]["physical_history"][0]
        scores, same, physical, curves = {}, {}, {}, {}
        event = onset is not None
        delta = row["arms"]["attention"]["mapping_sha256"]
        for arm, record in row["arms"].items():
            cdf = np.asarray(record["cdf"])
            values = record["physical_history"]
            if cdf.shape != (3, 49) or np.any(np.diff(cdf, axis=-1) < 0) or np.any((cdf < 0) | (cdf > 1)):
                raise ValueError("incorrect T04 generated path CDF")
            if values[0][-3:] != base or record["retained_bytes"] != (24 if arm == "target3" else 32):
                raise ValueError("incorrectly matched T04 target or storage")
            scores[arm] = ((cdf[:, -1] - event)**2).tolist()
            same[arm] = record["mapping_sha256"] == delta
            physical[arm] = np.mean(record["distance_metrics"], axis=0).tolist()
            curves[arm] = cdf.mean(axis=0).tolist()
        previous = control["scores"]
        scores.update(archived_direct_hgb=[previous["direct_hgb"]],
                      archived_var=[previous["target_history_var"]], archived_no_transition=[float(event)])
        scored.append(dict(**{k: row[k] for k in (*CASE_FIELDS, "query", "origin")}, onset=onset, direction=kind,
                          scores=scores, same=same, physical=physical, curve=curves,
                          attention_auxiliary_kind=row["arms"]["attention"]["operator"][1]))
    results = aggregate(scored, cfg)
    writez(SCORES, scored)
    parent.coverage._write(SUMMARY, dict(tracks=results, failures=0,
        config_sha256=DIGEST(CONFIG), forecast_sha256=DIGEST(FORECAST), scored_sha256=DIGEST(SCORES),
        verified_prior_archives=checked, score_seconds=perf_counter()-start,
        forecast_cost={field: forecasts[field] for field in ("elapsed_s", "worker_seconds", "arm_worker_seconds")}))
    for role, values in results.items():
        print(role, values["windows"], values["means"], flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "forecast", "score"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    try:
        if args.stage == "forecast":
            forecast(args.workers)
        else:
            {"freeze": freeze, "score": score}[args.stage]()
    except Exception:
        failure = DEST / f"{args.stage}.failure.json"
        if not failure.exists():
            parent.coverage._write(failure, dict(traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
