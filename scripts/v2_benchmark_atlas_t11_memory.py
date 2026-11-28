"""Refine a fixed Rg rollout against the registered ATLAS T11 onset score."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import tomllib
import traceback

import joblib
import mdtraj as md
import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import HistGradientBoostingClassifier

from prism import data
from prism.v2 import atlas
from prism.v2.labels import label_future
from prism.v2.operators import execute
from prism.v2.passage_training import hard_passage_probabilities, refine_passage_model
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_multitask as joint
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_benchmark_atlas_contact_memory_probe import memory_features
from scripts.v2_replay_atlas_context import restore_model


PATH_LEADS = (1, 2, 5, 10, 20, 35, 50)
DEADLINES = tuple(range(2, 51))
FIT_ARMS = {"path_only": (0., 20261218), "onset_a": (1., 20261218), "onset_b": (1., 20261219)}
DIRECT = {"direct_hgb": "hgb21_cdf", "hgb_ema_rms3": "hgb3_cdf"}
TREE = dict(max_iter=100, learning_rate=.07, max_leaf_nodes=15, min_samples_leaf=20,
            l2_regularization=1., early_stopping=False, random_state=20261220)


def native_case(args):
    root, case, local, protocol, registry = args
    tick = time.perf_counter()
    reference, observed = trial.load_case_geometry(root, case, local)
    query = joint.global_query(protocol, reference, observed, registry)
    allowed = [w for w in registry["risk"] if w["tasks"]]
    labels = [label_future(query.task, query.target, w["origin"]) for w in allowed]
    if any(w["event_lead"] != (label.event_frame-label.start if label.event else None)
           for w, label in zip(allowed, labels, strict=True)):
        raise ValueError("T11 target-only cohort does not reproduce the frozen labels")
    origins = np.asarray([w["origin"] for w in allowed], dtype=int)
    width = query.task.protocol.history_frames
    series = controls.encode("T11", query.target/query.encoding_scale)
    observed_only = series[origins[:, None] + np.arange(1-width, 1)]
    future = series[origins[:, None] + np.arange(1, query.task.horizon_frames+1)]
    rows = [dict({k: case[k] for k in joint.KEYS}, family="T11", kind="gyration",
                 query=query.task.id, origin=w["origin"], event_lead=w["event_lead"]) for w in allowed]
    return rows, observed_only, future, time.perf_counter()-tick


def observed_event(rows):
    # An onset at lead l needs a second positive frame at confirmation l+1.
    return np.asarray([r["event_lead"] + 1 if r["event_lead"] is not None else DEADLINES[-1] + 1 for r in rows])


def lead_features(x):
    leads = np.asarray(DEADLINES, dtype=float)/DEADLINES[-1]
    return np.column_stack((np.repeat(x, len(leads), axis=0), np.tile(leads, len(x))))


def fit_models(base, rows, observed, future, timings):
    models, traces = {"target_stream": base}, {}
    confirmation = observed_event(rows)
    for arm, (weight, seed) in FIT_ARMS.items():
        tick = time.perf_counter()
        models[arm], traces[arm] = refine_passage_model(base, observed, future, confirmation, np.ones(len(rows)),
            log_threshold=0., path_leads=PATH_LEADS, event_leads=DEADLINES, event_lead_weights=np.ones(len(DEADLINES)),
            temperature=.01, event_weight=weight, pairs=32, seed=seed, maxiter=60)
        timings[f"fit_{arm}_s"] += time.perf_counter()-tick
    features = memory_features(observed, base.decay)
    truth = (confirmation[:, None] <= DEADLINES).ravel()
    direct = {}
    for name, arm in DIRECT.items():
        x = lead_features(features[name])
        tick = time.perf_counter()
        direct[arm] = HistGradientBoostingClassifier(**TREE, monotonic_cst=[0]*(x.shape[-1]-1)+[1]).fit(x, truth)
        timings[f"fit_{arm}_s"] += time.perf_counter()-tick
    return models, traces, direct


def predicts(rows, observed, models, direct, seeds, blocks, timings):
    keys = trial.forecast_seed_keys([controls._window_key(row) for row in rows])
    noise = [trial.forecast_innovations(keys, seed, DEADLINES[-1], 2, blocks)[..., :1] for seed in seeds]
    forecast = {}
    for arm, model in models.items():
        tick = time.perf_counter()
        cdf = [hard_passage_probabilities(model.generate_batch(observed, draw)[..., 0], threshold=0.,
                 direction="above", dwell=2, leads=DEADLINES) for draw in noise]
        forecast[arm] = np.stack(cdf, axis=1)
        timings[f"predict_{arm}_s"] += time.perf_counter()-tick
    features = memory_features(observed, models["target_stream"].decay)
    for name, arm in DIRECT.items():
        tick = time.perf_counter()
        cdf = direct[arm].predict_proba(lead_features(features[name]))[:, 1].reshape(len(observed), 1, len(DEADLINES))
        if np.any(np.diff(cdf, axis=-1) < -1e-12):
            raise ValueError("direct event comparator predicted a nonmonotonic CDF")
        forecast[arm] = cdf
        timings[f"predict_{arm}_s"] += time.perf_counter()-tick
    return forecast


def score_cases(packed, models, direct, protocol, old, timings):
    seeds, blocks = joint.seeds_and_blocks("T11", protocol)
    rows, max_delta = [], 0.
    for identities, observed, _, duration in packed:
        timings["native_projection_worker_s"] += duration
        if not identities:
            continue
        probabilities = predicts(identities, observed, models, direct, seeds, blocks, timings)
        for i, row in enumerate(identities):
            ref = old.pop(controls._window_key(row))
            if ref["event_lead"] != row["event_lead"]:
                raise ValueError("matched multi-task score archive disagrees on the onset")
            cdf = {name: p[i] for name, p in probabilities.items()}
            truth = observed_event([row])[:, None] <= DEADLINES
            seeded = {name: ((p-truth)**2).mean(axis=-1) for name, p in cdf.items()}
            delta = float(np.max(np.abs(seeded["target_stream"] - ref["seeded"]["target_stream"])))
            if delta > 1e-12:
                raise ValueError("original T11 target stream score changed")
            max_delta = max(delta, max_delta)
            values = {name: float(s.mean()) for name, s in seeded.items()}
            for name in ("target_history_var", "train_climatology", "persistence", "legacy_var21"):
                if name in ref["scores"]:
                    values[name] = ref["scores"][name]
            rows.append(dict(row, scores=values, cdf={name: p.tolist() for name, p in cdf.items()}))
    if old:
        raise ValueError("not all prior gauge-matched T11 windows were scored")
    return rows, max_delta


def replay(root, cases, rows, models, direct, protocol):
    seeds, blocks = joint.seeds_and_blocks("T11", protocol)
    saved = {controls._window_key(r): r for r in rows}
    result, counts = [], Counter()
    for case, _, reg in cases:
        role = case["track"]
        if role == "train" or counts[role] == 2:
            continue
        item = next((w for w in reg["risk"] if w["tasks"]), None)
        if not item:
            continue
        pdb = root / case["pdb"]
        replica = data.inspect_atlas(pdb, case["replica"])
        if (coverage._digest(pdb) != case["pdb_sha256"] or coverage._tag(replica.path) != case["xtc_stat"]
                or sha256(replica.sequence.encode()).hexdigest() != case["seq_hash"]):
            raise ValueError("T11 replay source changed")
        stride = round(protocol["stride_ns"]/replica.dt_ns)
        origin = item["origin"]
        width = protocol["retained_history_frames"][0]
        observed = atlas.build_structure(replica, np.arange(origin-width+1, origin+1)*stride)
        reference = replace(observed, xyz_nm=md.load_pdb(str(pdb)).xyz.astype(float))
        q = joint.global_query(protocol, reference, observed, reg)
        row = saved[(*controls._case_key(case), q.task.id, origin)]
        cdf = predicts([row], controls.encode("T11", q.target/q.encoding_scale)[None], models, direct, seeds, blocks, defaultdict(float))
        future = atlas.build_structure(replica, np.arange(origin+1, origin+q.task.horizon_frames+1)*stride)
        label = label_future(q.task, np.r_[q.target, execute(q.task.observable, future)], width-1)
        if (label.event_frame-label.start if label.event else None) != row["event_lead"]:
            raise ValueError("independent T11 replay found a different onset")
        delta = max(float(np.max(np.abs(p[0]-row["cdf"][arm]))) for arm, p in cdf.items())
        if delta > 1e-12:
            raise ValueError("restored T11 CDF differs from the original prefix predictions")
        result.append(dict(key=controls._window_key(row), max_delta=delta, probabilities=sum(p.size for p in cdf.values())))
        counts[role] += 1
    if counts != {"validation_protein": 2, "validation_replica": 2, "validation_replica_3": 2}:
        raise ValueError("T11 replay requires two native prefixes on each track")
    return result


def summaries(rows):
    scores = controls.summarize(rows)
    paired = {}
    rng = np.random.default_rng(controls.BOOTSTRAP_SEED)
    for track, groups in scores.items():
        arms = groups["T11"]
        n = arms["target_stream"]["clusters"]
        indices = rng.integers(n, size=(5000, n))
        paired[track] = {}
        for name in (*FIT_ARMS, *DIRECT.values()):
            for ref in ("target_stream", "target_history_var", "path_only", "hgb3_cdf", "hgb21_cdf", "legacy_var21"):
                if ref in arms and ref != name:
                    delta = np.asarray(arms[name]["cluster_scores"]) - arms[ref]["cluster_scores"]
                    paired[track][f"{name}-{ref}"] = dict(mean=float(delta.mean()),
                        ci95=np.quantile(delta[indices].mean(axis=1), [.025, .975]).tolist())
    return dict(scores=scores, paired=paired)


def load_checkpoint(args, registered_parents):
    files = {key: args.source.with_suffix(f".{suffix}") for key, suffix in (("config", "config.json"), ("fit", "fit.json"),
                ("raw", "raw.json.gz"), ("summary", "summary.json"), ("replay", "replay.json"))}
    config, fit, summary = (json.loads(files[part].read_bytes()) for part in ("config", "fit", "summary"))
    hashes = {part: coverage._digest(path) for part, path in files.items()}
    if (config["schema"] != "prism-atlas-matched-task-rollout-v1" or config["parents"] != registered_parents
            or summary["failures"] or any(summary[f"{part}_sha256"] != h for part, h in hashes.items() if part != "summary")
            or fit["config_sha256"] != hashes["config"]):
        raise ValueError("the existing T11 model or independent rollout archive changed")
    with gzip.open(files["raw"], "rt") as stream:
        rows = [r for r in json.load(stream)["rows"] if r["family"] == "T11"]
    return fit["models"]["gyration:target"], {controls._window_key(r): r for r in rows}, {
        str(path): hashes[part] for part, path in files.items()}


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("selector", "r3-registry", "protocol", "contact-reference", "source", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    paths = {key: args.out.with_suffix(f".{suffix}") for key, suffix in (("config", "config.json"),
             ("raw", "raw.json.gz"), ("fit", "fit.json"), ("direct", "direct.joblib"),
             ("replay", "replay.json"), ("summary", "summary.json"), ("failure", "failure.json"))}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError(args.out)
    cases, protocol, _, registry, parents, _ = joint.load_inputs(args)
    base, prior, checkpoint = load_checkpoint(args, parents)
    files = ("scripts/v2_benchmark_atlas_t11_memory.py", "scripts/v2_benchmark_atlas_multitask.py",
             "scripts/v2_benchmark_atlas_context.py", "scripts/v2_register_atlas_multitask.py",
             "scripts/v2_benchmark_atlas_contact_memory_probe.py", "prism/v2/passage_training.py",
             "prism/v2/rollout_training.py", "prism/v2/streaming_memory.py", "prism/v2/multistep_memory.py")
    coverage._write(paths["config"], dict(schema="prism-atlas-t11-free-onset-v1", parents=parents | checkpoint,
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        code_sha256={name: coverage._digest(coverage.ROOT / name) for name in files},
        grid=dict(stride_ns=protocol["stride_ns"], history_ns=protocol["observed_history_ns"],
                  forecast_ns=protocol["prediction_ns"]), metric=protocol["metric"], label=protocol["event"],
        train=dict(track="registered R1 common prefixes", arms=FIT_ARMS, initial="frozen two-scalar Rg stream",
             horizon_grid=DEADLINES, onset_weights="equal", path_leads=PATH_LEADS, temperature_log_ratio=.01,
             pairs=32, maxiter=60, direct=dict(encoding=DIRECT, monotone_confirmation_lead=True,
                                             sklearn=sklearn_version, parameters=TREE)),
        evaluation=dict(seeds=protocol["seeds"], samples=protocol["rollout_samples"], roles=registry), workers=args.workers))
    digest = coverage._digest(paths["config"])
    print(paths["config"], digest, flush=True)
    atlas_root = Path(tomllib.loads((coverage.ROOT / "configs/local.toml").read_text())["paths"]["atlas"])
    start = time.perf_counter()
    timings = defaultdict(float)

    def inputs(training):
        return ((atlas_root, case, local, protocol, reg) for case, local, reg in cases
                 if (case["track"] == "train") == training)

    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            packed = list(pool.map(native_case, inputs(True)))
        train = [r for rows, _, _, _ in packed for r in rows]
        expected = registry["train"]
        if (len(train), sum(r["event_lead"] is not None for r in train)) != (expected["common_origins"], expected["common_events"]):
            raise ValueError("target-only optimization must use the registered training risk set")
        timings["native_training_projection_worker_s"] = sum(dt for _, _, _, dt in packed)
        models, traces, direct = fit_models(restore_model(base, controls.RIDGE), train,
            np.concatenate([x for _, x, _, _ in packed]), np.concatenate([y for _, _, y, _ in packed]), timings)
        print("fixed Rg fits", {name: trace["accepted"] for name, trace in traces.items()}, flush=True)
        keys = {("gyration", name): arm for name, arm in models.items()}
        states = trial.dynamics_artifact(keys, {"gyration:target_stream": base["training_windows"],
                                              **{f"gyration:{name}": len(train) for name in FIT_ARMS}}, {})
        with paths["direct"].open("xb") as f:
            joblib.dump(direct, f, compress=3)
        coverage._write(paths["fit"], dict(config_sha256=digest, direct_sha256=coverage._digest(paths["direct"]),
            models=states, traces=traces, training_rows=train))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows, max_delta = score_cases(pool.map(native_case, inputs(False)), models, direct, protocol, prior, timings)
        restored = {name.split(":")[1]: restore_model(state, controls.RIDGE)
                    for name, state in json.loads(paths["fit"].read_bytes())["models"].items()}
        check = replay(atlas_root, cases, rows, restored, joblib.load(paths["direct"]), protocol)
        fit_hash = coverage._digest(paths["fit"])
        coverage._write(paths["replay"], dict(config_sha256=digest, fit_sha256=fit_hash, failures=[], results=check))
        with paths["raw"].open("xb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0) as packed:
            packed.write(json.dumps(rows, separators=(",", ":"), allow_nan=False).encode())
        coverage._write(paths["summary"], dict(config_sha256=digest, fit_sha256=fit_hash, raw_sha256=coverage._digest(paths["raw"]),
            replay_sha256=coverage._digest(paths["replay"]), direct_sha256=coverage._digest(paths["direct"]),
            elapsed_s=time.perf_counter()-start, timings_s=dict(timings), failures=[], baseline_score_max_delta=max_delta,
            **summaries(rows)))
    except Exception:
        coverage._write(paths["failure"], dict(config_sha256=digest, elapsed_s=time.perf_counter()-start,
                        timings_s=dict(timings), error=traceback.format_exc()))
        raise
    print(paths["summary"], coverage._digest(paths["summary"]), len(rows), "registered T11 target windows", flush=True)


if __name__ == "__main__":
    main()
