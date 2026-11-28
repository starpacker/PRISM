"""Compare fixed-mapping path and first-passage training on registered ATLAS T04."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import tomllib
import traceback

import numpy as np

from prism.v2.labels import label_future
from prism.v2.operators import execute
from prism.v2.passage_training import hard_passage_probabilities, refine_passage_model
from scripts import v2_benchmark_atlas_contact_memory as memory
from scripts import v2_benchmark_atlas_context as context
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_benchmark_atlas_context_sampling import load_checkpoint
from scripts.v2_benchmark_atlas_r3_scores import load_registry
from scripts.v2_replay_atlas_context import load_prefix, restore_model


EVENT_LEADS = (5, 10, 20, 35, 50)
TRAIN_ARMS = {"risk_path": (0., 20261208), "path_passage_a": (1., 20261208), "path_passage_b": (1., 20261209)}
PAIRS = 32
TEMPERATURE = .01
MAXITER = 60
REFERENCE_ARMS = ("target_history_var", "direct_hgb", "fixed_by_kind", "learned_rank")


def load_r3_scores(prefix, registry, checkpoint):
    paths = [prefix.with_suffix(f".{s}") for s in ("config.json", "summary.json", "raw.json.gz")]
    digests = {str(p): coverage._digest(p) for p in paths}
    config, summary = (json.loads(p.read_bytes()) for p in paths[:2])
    if (config["r3_registry"] != registry or config["r3_models"] != checkpoint or summary["failures"]
            or summary["config_sha256"] != digests[str(paths[0])] or summary["raw_sha256"] != digests[str(paths[2])]):
        raise ValueError("the R3 comparison or its checkpoints changed")
    with gzip.open(paths[2], "rt") as f:
        rows = json.load(f)["rows"]
    return rows, digests


def training_windows(cases):
    observed, future, confirmations, directions, rows = [], [], [], [], []
    for identity, kind, task, encoded, risk in cases:
        if (identity["track"] != "train" or identity["replica"] != 1 or task.dwell_frames != 2
                or task.prediction.threshold != coverage.CONTACT_NM):
            raise ValueError("training requires registered T04 risk windows on R1")
        if not risk:
            continue
        width, steps = task.protocol.history_frames, task.horizon_frames
        origins = np.array([r["start"] for r in risk])
        observed.append(encoded[origins[:, None] + np.arange(1 - width, 1)])
        future.append(encoded[origins[:, None] + np.arange(1, steps + 1)])
        sign = 1 if task.prediction.direction == "above" else -1
        for row in risk:
            onset = row["event_lead"]
            confirmations.append(steps + 1 if onset is None else onset + task.dwell_frames - 1)
            directions.append(sign)
            rows.append(dict(identity, kind=kind, query=task.id, origin=row["start"], event_lead=onset))
    return (np.concatenate(observed), np.concatenate(future), np.asarray(confirmations), np.asarray(directions)), rows


def forecasts(task, history, keys, models, timings):
    paths = {name: [] for name in models}
    ids = [int.from_bytes(sha256(json.dumps(k).encode()).digest()[:4], "little") for k in keys]
    for seed in controls.SEEDS:
        tick = time.perf_counter()
        # Reuse the target innovation component of the registered projector stream.
        noise = np.stack([np.random.default_rng(np.random.SeedSequence([seed, key])).normal(
            size=(task.horizon_frames, controls.ROLLOUT_SAMPLES, 2)) for key in ids]).swapaxes(1, 2)[..., :1]
        timings["innovations_s"] += time.perf_counter() - tick
        for name, model in models.items():
            tick = time.perf_counter()
            paths[name].append(controls.decode("T04", model.generate_batch(history, noise)))
            timings[f"rollout_{name}_s"] += time.perf_counter() - tick
    return {name: np.stack(draws, axis=1) for name, draws in paths.items()}


def readout(task, paths):
    return {name: hard_passage_probabilities(ensemble, threshold=task.prediction.threshold,
                direction=task.prediction.direction, dwell=task.dwell_frames, leads=EVENT_LEADS)
            for name, ensemble in paths.items()}


def distance_crps(paths, truth):
    lead_indices = np.asarray(memory.LEADS) - 1
    residual = paths[..., lead_indices] - truth[:, None, None, lead_indices]
    count = residual.shape[-2]
    weights = (2 * np.arange(count) - count + 1) / count**2
    spread = np.sum(np.sort(residual, axis=-2) * weights[:, None], axis=-2)
    return (np.abs(residual).mean(axis=-2) - spread).mean(axis=-1)


def evaluate(cases, reference, models, timings):
    prior = {controls._window_key(r): r for r in reference if r["family"] == "T04"}
    rows, parity = [], 0.
    for identity, kind, task, encoded, risk in cases:
        if not risk:
            continue
        measured = [dict(identity, family="T04", query=task.id, kind=kind, origin=r["start"],
                         event_lead=r["event_lead"]) for r in risk]
        keys = [controls._window_key(row) for row in measured]
        origins = np.array([r["start"] for r in risk])
        width, horizon = task.protocol.history_frames, task.horizon_frames
        history = encoded[origins[:, None] + np.arange(1 - width, 1)]
        paths = forecasts(task, history, keys, models, timings)
        tick = time.perf_counter()
        probability = readout(task, paths)
        truth = np.exp(encoded[origins[:, None] + np.arange(1, horizon + 1), 0])
        crps = {name: distance_crps(value, truth) for name, value in paths.items()}
        for i, (row, key) in enumerate(zip(measured, keys, strict=True)):
            registered = prior.pop(key)
            if registered["event_lead"] != row["event_lead"]:
                raise ValueError("registered contact event changed")
            event = row["event_lead"] is not None
            by_arm = {name: (values[i, :, -1] - event)**2 for name, values in probability.items()}
            delta = float(np.max(np.abs(by_arm["target_stream"] - registered["candidate_scores_seeded"]["stop"])))
            if delta > 1e-10:
                raise ValueError(f"frozen target-only scores changed at {key}: {delta}")
            parity = max(parity, delta)
            scores = {name: registered["scores"][name] for name in (*REFERENCE_ARMS, "train_climatology")}
            scores.update((name, float(value.mean())) for name, value in by_arm.items())
            row.update(scores=scores, seeded_cumulative={name: a[i].tolist() for name, a in probability.items()},
                       distance_crps_nm={name: a[i].tolist() for name, a in crps.items()})
            rows.append(row)
        timings["path_readout_and_score_s"] += time.perf_counter() - tick
    if prior:
        raise ValueError("the new experiment missed registered T04 risk windows")
    return rows, parity


def report(rows, *, names=("target_stream", *TRAIN_ARMS), comparisons=None):
    scores = controls.summarize(rows)
    rng = np.random.default_rng(controls.BOOTSTRAP_SEED)
    paired, profiles = {}, {}
    if comparisons is None:
        comparisons = [(name, other) for name in TRAIN_ARMS for other in ("target_stream", "target_history_var", "direct_hgb")]
        comparisons.extend((name, "risk_path") for name in ("path_passage_a", "path_passage_b"))
    for track, groups in sorted(scores.items()):
        paired[track], profiles[track] = {}, {}
        for family, arms in sorted(groups.items()):
            n = arms["target_stream"]["clusters"]
            draws = rng.integers(n, size=(5000, n))
            paired[track][family] = {}
            for name, other in comparisons:
                delta = np.asarray(arms[name]["cluster_scores"]) - arms[other]["cluster_scores"]
                paired[track][family][f"{name}-{other}"] = dict(mean=float(delta.mean()),
                    ci95=np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist())
            grouped = defaultdict(lambda: defaultdict(list))
            for row in rows:
                if row["track"] != track or family not in ("T04", f"T04_{row['kind']}"):
                    continue
                onset = row["event_lead"]
                labels = np.asarray(EVENT_LEADS) >= (onset + 1 if onset is not None else 51)
                probabilities = np.stack([row["seeded_cumulative"][name] for name in names])
                distance = [np.mean(row["distance_crps_nm"][name]) for name in names]
                grouped[row["cluster"]][row["system"]].append(np.r_[labels, probabilities.mean(axis=1).ravel(),
                    ((probabilities - labels)**2).mean(axis=1).ravel(), distance])
            values = np.mean([np.mean([np.mean(w, axis=0) for w in proteins.values()], axis=0)
                              for proteins in grouped.values()], axis=0)
            observed, forecast, brier, distance = np.split(values, np.cumsum([len(EVENT_LEADS),
                len(names) * len(EVENT_LEADS), len(names) * len(EVENT_LEADS)]))
            profiles[track][family] = dict(observed=observed.tolist(),
                predicted=dict(zip(names, forecast.reshape(len(names), -1).tolist(), strict=True)),
                brier=dict(zip(names, brier.reshape(len(names), -1).tolist(), strict=True)),
                distance_crps_nm=dict(zip(names, distance.tolist(), strict=True)))
    return dict(scores=scores, paired=paired, deadline_profiles=profiles)


def replay(atlas_root, cases, rows, config, models):
    sources = {controls._case_key(case): case for case in cases}
    counts, checks = Counter(), []
    for row in rows:
        bucket = row["track"], row["kind"]
        if counts[bucket] >= 2:
            continue
        counts[bucket] += 1
        case = sources[controls._case_key(row)]
        key = controls._window_key(row)
        tick = time.perf_counter()
        desc, task, observed, _, replica, stride = load_prefix(atlas_root, case, row, config)
        load_s = time.perf_counter() - tick
        target = execute(task.observable, observed)
        timings = defaultdict(float)
        paths = forecasts(task, controls.encode("T04", target)[None], [key], models, timings)
        probabilities = readout(task, paths)
        origin = row["origin"]
        truth = context.atlas.build_structure(replica, (origin + np.arange(1, task.horizon_frames + 1)) * stride)
        actual = execute(task.observable, truth)
        label = label_future(task, np.r_[target, actual], task.protocol.history_frames - 1)
        if (label.event_frame - label.start if label.event else None) != row["event_lead"]:
            raise ValueError("independent replay produced a different event onset")
        paths_error = max(float(np.max(np.abs(distance_crps(ensemble, actual[None])[0]
                               - row["distance_crps_nm"][name]))) for name, ensemble in paths.items())
        probability_error = max(float(np.max(np.abs(values[0] - row["seeded_cumulative"][name])))
                                for name, values in probabilities.items())
        if max(paths_error, probability_error) > 1e-10 or coverage._tag(replica.path) != case["xtc_stat"]:
            raise ValueError(f"independent first-passage replay did not match at {key}")
        checks.append(dict(identity=key, kind=desc["kind"], probability_max_delta=probability_error,
                           distance_crps_max_delta=paths_error, loading_s=load_s, timings_s=dict(timings)))
    return checks


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--r3-registry", type=Path, required=True)
    parser.add_argument("--r3-scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = {name: args.out.with_suffix(f".{ext}") for name, ext in (("config", "config.json"),
        ("fit", "fit.json"), ("raw", "raw.json.gz"), ("summary", "summary.json"),
        ("replay", "replay.json"), ("failure", "failure.json"))}
    if any(p.exists() for p in paths.values()):
        raise FileExistsError(args.out)
    parent, prior_fit, _, prior_raw, checkpoint = load_checkpoint(args.source)
    r3_spec, r3_label, registry = load_registry(args.r3_registry, checkpoint)
    r3_rows, r3_checkpoint = load_r3_scores(args.r3_scores, registry, checkpoint)
    cohort, archive, reference, parents = context.load_inputs()
    context.add_direct_comparator(reference, parents)
    if parent["parents"] != parents or r3_spec["parents"] != parents:
        raise ValueError("source and R3 cohort fingerprints do not match")
    cohort["cases"] += r3_spec["cases"]
    archive["rows"] += r3_label["rows"]
    atlas_root = Path(tomllib.loads((coverage.ROOT / "configs/local.toml").read_text())["paths"]["atlas"])
    code = dict.fromkeys((*parent["code_sha256"], "prism/v2/passage_training.py", "prism/v2/rollout_training.py",
                          "scripts/v2_benchmark_atlas_passage.py", "scripts/v2_benchmark_atlas_contact_memory.py",
                          "scripts/v2_benchmark_atlas_r3_scores.py"))
    base = restore_model(prior_fit["dynamics"]["distance:target"], parent["dynamics_ridge"])
    config = dict(schema="prism-atlas-t04-first-passage-training-v1", parents=parents,
        checkpoints={**checkpoint, **registry, **r3_checkpoint}, code_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True).strip(),
        code_sha256={f: coverage._digest(coverage.ROOT / f) for f in code},
        stride_ns=parent["stride_ns"], W_ns=parent["W_ns"], prediction_ns=parent["prediction_ns"],
        rollout_seeds=controls.SEEDS, samples=controls.ROLLOUT_SAMPLES,
        history_frames=base.observed_frames, persistent_scalars=base.cached_scalars,
        primary_metric="registered strict two-frame event Brier at 5 ns", event_leads=EVENT_LEADS,
        distance_crps_leads=memory.LEADS, warm_start="frozen exact-target Projector distance:target",
        train=dict(track="R1 registered risk windows", path_leads=memory.LEADS, event_leads=EVENT_LEADS,
                   arms=TRAIN_ARMS, maxiter=MAXITER, independent_pairs=PAIRS, log_distance_temperature=TEMPERATURE,
                   event_weights="balanced directions; half the weight at the final deadline",
                   stability="same two-scalar state, Jury constrained drift; fixed decay and normalization"))
    coverage._write(paths["config"], config)
    digest = coverage._digest(paths["config"])
    print(paths["config"], digest, flush=True)
    start = time.perf_counter()
    timings = defaultdict(float)
    try:
        data, training = training_windows(memory.contact_cases(atlas_root, cohort, archive, training=True, timings=timings))
        models, traces = {"target_stream": base}, {}
        if Counter(row["kind"] for row in training) != {"formation": 831, "break": 489}:
            raise ValueError("the frozen R1 training risk denominator changed")
        for name, (weight, seed) in TRAIN_ARMS.items():
            tick = time.perf_counter()
            models[name], traces[name] = refine_passage_model(base, *data, log_threshold=np.log(coverage.CONTACT_NM),
                path_leads=memory.LEADS, event_leads=EVENT_LEADS, temperature=TEMPERATURE, event_weight=weight,
                pairs=PAIRS, seed=seed, maxiter=MAXITER)
            timings[f"fit_{name}_s"] = time.perf_counter() - tick
            print(name, traces[name], flush=True)
        rows, parity = evaluate(memory.contact_cases(atlas_root, cohort, archive, training=False, timings=timings),
                                [*prior_raw["rows"], *r3_rows], models, timings)
        stats = report(rows)
        state = {name: memory.serialized_state(model) for name, model in models.items()}
        coverage._write(paths["fit"], dict(config_sha256=digest, diagnostics=traces, dynamics=state))
        saved = json.loads(paths["fit"].read_bytes())["dynamics"]
        restored = {name: restore_model(dict(model, decay=model["decays"][0]), model["ridge"])
                    for name, model in saved.items()}
        evidence = replay(atlas_root, cohort["cases"], rows, config, restored)
    except Exception:
        coverage._write(paths["failure"], dict(config_sha256=digest, error=traceback.format_exc(), timings_s=dict(timings)))
        raise
    with paths["raw"].open("xb") as stream:
        with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as packed:
            packed.write(json.dumps(dict(training=training, rows=rows), separators=(",", ":"), allow_nan=False).encode())
    fit_hash = coverage._digest(paths["fit"])
    coverage._write(paths["replay"], dict(config_sha256=digest, fit_sha256=fit_hash, failures=[], results=evidence))
    coverage._write(paths["summary"], dict(config_sha256=digest, fit_sha256=fit_hash, raw_sha256=coverage._digest(paths["raw"]),
        replay_sha256=coverage._digest(paths["replay"]), elapsed_s=time.perf_counter() - start, failures=[],
        target_score_max_delta=parity, timings_s=dict(timings), **stats))
    print(paths["summary"], coverage._digest(paths["summary"]), f"{len(rows)} scored, {len(evidence)} prefixes replayed")


if __name__ == "__main__":
    main()
