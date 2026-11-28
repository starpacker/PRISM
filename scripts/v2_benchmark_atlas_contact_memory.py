"""Compare compact contact dynamics and a direct event predictor on frozen ATLAS."""

from argparse import ArgumentParser
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import tomllib
import traceback

import joblib
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import HistGradientBoostingClassifier

from prism.v2.dynamics import TokenDynamics, generate_batch, make_windows
from prism.v2.labels import in_state
from prism.v2.multistep_memory import refine_streaming
from prism.v2.streaming_memory import MultiTimescaleMemory, StreamingMemory
from prism.v2.taskspec import parse_task
from scripts import v2_benchmark_atlas_context as context_trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_benchmark_task_coverage_v2 as extension


LAG = (3, 8, 21)
SINGLE = {"single_slow": 1.0, "single_fast": 0.1}
BANKS = {"last_frame_and_slow": (0.0, 1.0), "fast_and_slow": (0.1, 1.0)}
LEADS = (1, 2, 5, 10, 20, 35, 50)
REFINE_MAXITER = 70
DIRECT_CONFIG = dict(max_iter=128, learning_rate=.07, max_leaf_nodes=15,
                     min_samples_leaf=20, l2_regularization=1.0, early_stopping=False,
                     random_state=20261204)


def contact_cases(atlas_root, cohort, archive, *, training, timings):
    for case, row in zip(cohort["cases"], archive["rows"], strict=True):
        if (case["track"] == "train") != training:
            continue
        tick = time.perf_counter()
        filtered = {**case, "queries": [q for q in case["queries"] if q["family"] == "T04"]}
        projected = controls.load_projected(atlas_root, filtered)
        timing = "train_projection_s" if training else "dev_projection_s"
        timings[timing] += time.perf_counter() - tick
        identity = {field: case[field] for field in extension.KEY_FIELDS}
        expected = {q["task_id"]: q for q in row["queries"] if q["family"] == "T04"}
        for desc in filtered["queries"]:
            task = parse_task(desc["task"])
            w, length = task.protocol.history_frames, task.horizon_frames
            values = projected[task.id]
            starts = coverage.window_origins(len(values), w, length)
            risk = coverage.contact_windows(values, starts, task)
            if risk != expected[task.id]["risk_windows"]:
                raise ValueError(f"registered contact labels changed for {case['system']}/{task.id}")
            encoded = controls.encode("T04", values)
            yield identity, desc["kind"], task, encoded, risk


def training_examples(cases):
    blocks, x_direct, y_direct = [], defaultdict(list), defaultdict(list)
    for identity, kind, task, encoded, risk in cases:
        if identity["track"] != "train":
            raise ValueError("models must use training cases exclusively")
        width, length = task.protocol.history_frames, task.horizon_frames
        if kind == "formation":
            # Both event directions share the same physical distance trajectory.
            count = len(encoded) - width - length + 1
            starts = np.arange(0, count, controls.FIT_HOP)
            indices = starts[:, None] + np.arange(width + length)
            common = encoded[indices]
            blocks.append((common[:, :width], common[:, width:]))
        if risk:
            origins = np.array([r["start"] for r in risk])
            indices = origins[:, None] - width + 1 + np.arange(width)
            x_direct[kind].append(encoded[indices, 0])
            y_direct[kind].extend(r["event_lead"] is not None for r in risk)
    x, y = (np.concatenate([b[i] for b in blocks]) for i in (0, 1))
    return x, y, x_direct, y_direct


def fit_models(cases, timings):
    x, y, x_direct, y_direct = training_examples(cases)
    models, diagnostics = {}, {}
    for h in LAG:
        name = f"lag{h}_common"
        tick = time.perf_counter()
        models[name] = TokenDynamics.fit(x[:, -h:], y, ridge=controls.RIDGE)
        timings["fit_" + name + "_s"] += time.perf_counter() - tick
    for name, half_life in SINGLE.items():
        tick = time.perf_counter()
        model = StreamingMemory.fit(x, y, half_life_ns=half_life,
                                    stride_ns=coverage.STRIDE_NS, ridge=controls.RIDGE)
        models[name] = model
        timings["fit_" + name + "_s"] += time.perf_counter() - tick
        tick = time.perf_counter()
        refined, trace = refine_streaming(model, x, y, leads=LEADS, maxiter=REFINE_MAXITER)
        models[name + "_refined"] = refined
        diagnostics[name + "_refined"] = trace
        timings["fit_" + name + "_refined_s"] += time.perf_counter() - tick
    for name, half_lives in BANKS.items():
        tick = time.perf_counter()
        models[name] = MultiTimescaleMemory.fit(
            x, y, half_lives_ns=half_lives, stride_ns=coverage.STRIDE_NS, ridge=controls.RIDGE,
        )
        timings["fit_" + name + "_s"] += time.perf_counter() - tick
    classifiers = {}
    for kind in sorted(x_direct):
        tick = time.perf_counter()
        target = np.asarray(y_direct[kind], dtype=bool)
        classifiers[kind] = HistGradientBoostingClassifier(**DIRECT_CONFIG).fit(np.concatenate(x_direct[kind]), target)
        if classifiers[kind].classes_.tolist() != [False, True]:
            raise ValueError("direct baseline requires both event outcomes")
        timings["fit_direct_" + kind + "_s"] += time.perf_counter() - tick
    return models, classifiers, diagnostics, dict(common=len(x), direct={k: len(v) for k, v in y_direct.items()})


def forecast(task, history, seeds, models, direct, timings):
    """Compute probabilities without access to future coordinates or event labels."""
    probabilities = defaultdict(list)
    for seed in controls.SEEDS:
        start = time.perf_counter()
        noise = np.stack([
            np.random.default_rng(np.random.SeedSequence([seed, key])).normal(
                size=(task.horizon_frames, controls.ROLLOUT_SAMPLES, 1))
            for key in seeds
        ]).swapaxes(1, 2)
        timings["innovations_s"] += time.perf_counter() - start
        for name, model in models.items():
            start = time.perf_counter()
            if isinstance(model, TokenDynamics):
                paths = generate_batch(model, history[:, -model.history:], noise)
            else:
                paths = model.generate_batch(history, noise)
            distances = controls.decode("T04", paths)
            states = in_state(distances, task.prediction.threshold, task.prediction.direction)
            hit = sliding_window_view(states, task.dwell_frames, axis=-1).all(axis=-1).any(axis=-1)
            probabilities[name].append(hit.mean(axis=1))
            timings["rollout_" + name + "_s"] += time.perf_counter() - start
    start = time.perf_counter()
    probabilities["direct_hgb"] = [direct.predict_proba(history[:, :, 0])[:, 1]]
    timings["inference_direct_s"] += time.perf_counter() - start
    return {k: np.stack(v, axis=1) for k, v in probabilities.items()}


def serialized_state(model):
    transition = model if isinstance(model, TokenDynamics) else model.transition
    result = dict(history=transition.history, mean=transition.mean.tolist(), scale=transition.scale.tolist(),
                  coef=transition.coef.tolist(), noise=transition.noise.tolist(), ridge=transition.ridge,
                  persistent_scalars=transition.history * transition.mean.size)
    if not isinstance(model, TokenDynamics):
        result["observed_frames"] = model.observed_frames
        decays = (model.decay,) if isinstance(model, StreamingMemory) else model.decays
        result["decays"] = decays
        drift = np.zeros((len(decays) + 1, len(decays) + 1))
        drift[:-1, :-1] = np.diag(decays)
        drift[:-1, -1] = np.asarray(1.0) - decays
    else:
        drift = np.zeros((model.history, model.history))
        drift[:-1, 1:] = np.eye(model.history - 1)
    drift[-1] = transition.coef[:-1, 0]
    result["spectral_radius"] = float(np.max(np.abs(np.linalg.eigvals(drift))))
    return result


def evaluate(cases, models, classifiers, reference, timings):
    prior = {controls._window_key(row): row for row in reference["rows"] if row["family"] == "T04"}
    scores = []
    for identity, kind, task, values, risk in cases:
        if not risk:
            continue
        rows = [dict(identity, family="T04", query=task.id, kind=kind,
                     origin=r["start"], event_lead=r["event_lead"]) for r in risk]
        keys = [controls._window_key(row) for row in rows]
        seeds = [int.from_bytes(sha256(json.dumps(key).encode()).digest()[:4], "little") for key in keys]
        width = task.protocol.history_frames
        indices = np.array([r["start"] for r in risk])[:, None] - width + 1 + np.arange(width)
        probabilities = forecast(task, values[indices], seeds, models, classifiers[kind], timings)
        for i, (row, key) in enumerate(zip(rows, keys, strict=True)):
            registered = prior.pop(key)
            if row["event_lead"] != registered["event_lead"]:
                raise ValueError("unpaired contact event")
            observed = row["event_lead"] is not None
            samples = {k: v[i].tolist() for k, v in probabilities.items()}
            row["scores"] = {**registered["scores"],
                             **{k: float(np.mean((v[i] - observed) ** 2)) for k, v in probabilities.items()}}
            row["forecast_probabilities"] = samples
            scores.append(row)
    if prior:
        raise ValueError(f"{len(prior)} missing registered contact evaluation windows")
    return scores


def compare(rows):
    scores = controls.summarize(rows)
    rng = np.random.default_rng(controls.BOOTSTRAP_SEED)
    contrasts, calibration = {}, {}
    for track, groups in sorted(scores.items()):
        contrasts[track], calibration[track] = {}, {}
        for group, arms in sorted(groups.items()):
            ref = np.asarray(arms["target_history_var"]["cluster_scores"])
            draws = rng.integers(len(ref), size=(5000, len(ref)))
            contrasts[track][group] = {
                k: dict(delta=float((np.asarray(a["cluster_scores"]) - ref).mean()),
                        ci95=np.quantile((np.asarray(a["cluster_scores"]) - ref)[draws].mean(axis=1),
                                         [.025, .975]).tolist())
                for k, a in arms.items()
            }
        track_rows = [row for row in rows if row["track"] == track]
        calibration[track] = dict(
            events=float(np.mean([row["event_lead"] is not None for row in track_rows])),
            predicted={name: float(np.mean([np.mean(row["forecast_probabilities"][name]) for row in track_rows]))
                       for name in track_rows[0]["forecast_probabilities"]},
        )
    return dict(scores=scores, paired_minus_archived_var=contrasts, calibration_pool=calibration)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new artifact filename prefix")
    args = parser.parse_args()
    paths = {name: args.out.with_suffix(suffix) for name, suffix in (
        ("config", ".config.json"), ("fit", ".fit.json"), ("raw", ".raw.json.gz"),
        ("direct", ".direct.joblib"), ("summary", ".summary.json"), ("failure", ".failure.json"),
    )}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError(args.out)
    cohort, archive, reference, parents = context_trial.load_inputs()
    atlas_root = Path(tomllib.loads((coverage.ROOT / "configs/local.toml").read_text())["paths"]["atlas"])
    names = ("scripts/v2_benchmark_atlas_contact_memory.py", "scripts/v2_benchmark_atlas_controls.py",
             "scripts/v2_benchmark_atlas_context.py", "scripts/v2_benchmark_task_coverage.py",
             "prism/v2/dynamics.py", "prism/v2/streaming_memory.py", "prism/v2/multistep_memory.py",
             "prism/v2/atlas.py", "prism/v2/operators.py", "prism/v2/taskspec.py",
             "prism/v2/labels.py", "prism/memory.py", "prism/data.py")
    config = dict(
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        code_sha256={name: coverage._digest(coverage.ROOT / name) for name in names},
        parents=parents, scope="T04 train R1, held R2, unseen development, sealed confirmation excluded",
        metric="hard event Brier on the identical registered eligibility set",
        observed_frames=21, stride_ns=coverage.STRIDE_NS, forecast_ns=coverage.HORIZON_NS,
        training="all physical arms fit identical complete W and future origins, direction pair deduplicated",
        training_hop=controls.FIT_HOP, ridge=controls.RIDGE, samples=controls.ROLLOUT_SAMPLES,
        seeds=controls.SEEDS, lags=LAG, single_half_lives_ns=SINGLE, bank_half_lives_ns=BANKS,
        refine=dict(leads=LEADS, maxiter=REFINE_MAXITER, target="Gaussian marginal CRPS in log distance"),
        direct=dict(fits="registered eligible train windows per direction", **DIRECT_CONFIG),
    )
    coverage._write(paths["config"], config)
    cfg = coverage._digest(paths["config"])
    print(paths["config"], cfg, flush=True)
    timings = defaultdict(float)
    tick = time.perf_counter()
    try:
        models, classifiers, trace, counts = fit_models(
            contact_cases(atlas_root, cohort, archive, training=True, timings=timings), timings)
        print("training complete", counts, flush=True)
        rows = evaluate(contact_cases(atlas_root, cohort, archive, training=False, timings=timings),
                        models, classifiers, reference, timings)
        summary = compare(rows)
    except Exception:
        coverage._write(paths["failure"], dict(config_sha256=cfg, error=traceback.format_exc(), timings_s=dict(timings)))
        raise
    joblib.dump(classifiers, paths["direct"], compress=3)
    coverage._write(paths["fit"], dict(config_sha256=cfg, models={k: serialized_state(v) for k, v in models.items()},
                                      direct_sha256=coverage._digest(paths["direct"]), training_windows=counts,
                                      multistep_train_objectives=trace))
    with paths["raw"].open("xb") as stream:
        with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as writer:
            writer.write(json.dumps(rows, allow_nan=False, separators=(",", ":")).encode())
    coverage._write(paths["summary"], dict(config_sha256=cfg, fit_sha256=coverage._digest(paths["fit"]),
        raw_sha256=coverage._digest(paths["raw"]), elapsed_s=time.perf_counter() - tick, timings_s=dict(timings),
        failures=[], **summary))
    for track, groups in summary["scores"].items():
        print(track, {k: round(v["macro_score"], 7) for k, v in groups["T04"].items()})


if __name__ == "__main__":
    main()
