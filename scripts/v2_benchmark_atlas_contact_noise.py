"""Compare compact drift or noise refinements on the frozen ATLAS T04 cohort."""

from argparse import ArgumentParser
from collections import defaultdict
import gzip
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib
import traceback

import joblib
import numpy as np

from prism.v2.dynamics import TokenDynamics
from prism.v2.residual_drift import COEFFICIENT_LIMITS, fit_residual_drifts
from prism.v2.state_dependent_noise import LOG_SCALE_LIMIT, fit_state_noise
from prism.v2.streaming_memory import StreamingMemory
from scripts import v2_benchmark_atlas_contact_memory as memory
from scripts import v2_benchmark_atlas_context as context
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_task_coverage as coverage


FIT_SUBSAMPLE = 4
TRAIN_PAIRS = 8
TRAIN_SEED = 20261205
TRAIN_MAXITER = 45
BASE = "single_slow_refined"
CONSTANT = "constant_scale_refit"
CONDITIONAL = "state_dependent_scale"
AFFINE = "linear_drift_refit"
NONLINEAR = "bounded_nonlinear_drift"


def load_reference(reference, parents):
    context.add_direct_comparator(reference, parents)
    config = context.CONTACT_REFERENCE_CONFIG
    fit_path, direct_path = config.with_suffix("").with_suffix(".fit.json"), config.with_suffix("").with_suffix(".direct.joblib")
    parent_summary = json.loads(context.CONTACT_REFERENCE_SUMMARY.read_bytes())
    fitted = json.loads(fit_path.read_bytes())
    fit_hash, direct_hash = (coverage._digest(path) for path in (fit_path, direct_path))
    if (fitted["config_sha256"] != context.CONTACT_CONFIG_SHA256 or fit_hash != parent_summary["fit_sha256"]
            or direct_hash != fitted["direct_sha256"]):
        raise ValueError("the frozen T04 memory or direct predictor checkpoint changed")
    parents.update({str(path.relative_to(coverage.ROOT)): h for path, h in
                    ((fit_path, fit_hash), (direct_path, direct_hash))})
    saved = fitted["models"][BASE]
    mean, scale, coef, noise = (np.asarray(saved[name], dtype=float) for name in ("mean", "scale", "coef", "noise"))
    (decay,) = saved["decays"]
    base = StreamingMemory(TokenDynamics(saved["history"], mean, scale, coef, noise, saved["ridge"]),
                           saved["observed_frames"], decay)
    with gzip.open(context.CONTACT_REFERENCE_RAW, "rt") as stream:
        archived = json.load(stream)
    return base, direct_path, archived, fitted["training_windows"]["common"]


def verify_paired_replay(rows, archived):
    differences = {BASE: 0., "direct_hgb": 0.}
    prior = {controls._window_key(row): row for row in archived}
    if len(prior) != len(archived):
        raise ValueError("duplicate archived T04 window")
    for row in rows:
        expected = prior.pop(controls._window_key(row))
        if row["event_lead"] != expected["event_lead"]:
            raise ValueError("the T04 event lead differs from the archived reference")
        for arm in differences:
            delta = np.asarray(row["forecast_probabilities"][arm]) - expected["forecast_probabilities"][arm]
            differences[arm] = max(differences[arm], float(np.max(np.abs(delta))))
    if prior or max(differences.values()) > 1e-12:
        raise ValueError("T04 window denominator or restored reference forecasts changed")
    return differences


def compare(rows, *, drift=False):
    summary = memory.compare(rows)
    rng = np.random.default_rng(controls.BOOTSTRAP_SEED)
    contrasts = {}
    first, second = (AFFINE, NONLINEAR) if drift else (CONSTANT, CONDITIONAL)
    pairs = [(first, BASE), (second, BASE), (second, first), (second, "direct_hgb")]
    for track, groups in sorted(summary["scores"].items()):
        contrasts[track] = {}
        for group, arms in sorted(groups.items()):
            n = arms[BASE]["clusters"]
            draws = rng.integers(n, size=(5000, n))
            contrasts[track][group] = {}
            for method, other in pairs:
                delta = np.asarray(arms[method]["cluster_scores"]) - arms[other]["cluster_scores"]
                contrasts[track][group][f"{method}-{other}"] = dict(mean=float(delta.mean()),
                    ci95=np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist())
    return dict(summary, **{"paired_drift" if drift else "paired_noise": contrasts})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new experiment filename prefix")
    parser.add_argument("--drift", action="store_true", help="compare three-parameter affine and tanh drift corrections")
    args = parser.parse_args()
    paths = {name: args.out.with_suffix(suffix) for name, suffix in (
        ("config", ".config.json"), ("fit", ".fit.json"), ("raw", ".raw.json.gz"),
        ("summary", ".summary.json"), ("failure", ".failure.json"),
    )}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError(args.out)
    cohort, archive, reference, parents = context.load_inputs()
    base, direct_path, archived, expected_train = load_reference(reference, parents)
    atlas_root = Path(tomllib.loads((coverage.ROOT / "configs/local.toml").read_text())["paths"]["atlas"])
    names = ("scripts/v2_benchmark_atlas_contact_noise.py", "scripts/v2_benchmark_atlas_contact_memory.py",
             "scripts/v2_benchmark_atlas_context.py", "scripts/v2_benchmark_atlas_controls.py",
             "scripts/v2_benchmark_task_coverage.py", "scripts/v2_benchmark_task_coverage_v2.py",
             "prism/v2/state_dependent_noise.py", "prism/v2/residual_drift.py", "prism/v2/rollout_training.py",
             "prism/v2/streaming_memory.py", "prism/v2/dynamics.py",
             "prism/v2/multistep_memory.py", "prism/v2/atlas.py", "prism/v2/taskspec.py",
             "prism/v2/operators.py", "prism/v2/labels.py", "prism/memory.py", "prism/data.py")
    training = dict(objective="free-rollout paired-draw log-distance marginal CRPS", seed=TRAIN_SEED,
                    sample_pairs=TRAIN_PAIRS, maxiter=TRAIN_MAXITER, leads=memory.LEADS,
                    deterministic_window_stride=FIT_SUBSAMPLE, base=BASE)
    if args.drift:
        training.update(new_parameters_per_arm=3, absolute_limits=COEFFICIENT_LIMITS,
            basis="bias, standardized current coordinate, current minus memory; tanh on both state terms for nonlinear",
            comparison="fixed constant innovation noise and two-scalar state, affine versus bounded nonlinear drift",
            stability="spectral constraint on refitted affine; frozen stable linear tail plus bounded nonlinear residual")
    else:
        training.update(conditional_features="tanh of current log distance and deviation from past summary, standardized",
            scale_multiplier_bounds=[np.exp(-LOG_SCALE_LIMIT), np.exp(LOG_SCALE_LIMIT)],
            comparison="drift and state fixed; free scale intercept versus intercept plus state terms")
    config = dict(schema="prism-atlas-contact-drift-v1" if args.drift else "prism-atlas-contact-noise-v1", parents=parents,
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        code_sha256={name: coverage._digest(coverage.ROOT / name) for name in names},
        scope="train R1, independent R2 development, unseen protein development; confirmation excluded",
        metric="the unchanged T04 first passage Brier and risk sets", history_ns=coverage.HISTORY_NS,
        observed_frames=base.observed_frames, stride_ns=coverage.STRIDE_NS, horizon_ns=coverage.HORIZON_NS,
        persistent_scalars=base.cached_scalars, source_train_hop=controls.FIT_HOP,
        train=training,
        seeds=controls.SEEDS, samples_per_seed=controls.ROLLOUT_SAMPLES, bootstrap_seed=controls.BOOTSTRAP_SEED)
    coverage._write(paths["config"], config)
    digest = coverage._digest(paths["config"])
    print(paths["config"], digest, flush=True)
    timings = defaultdict(float)
    start = perf_counter()
    try:
        x, y, _, _ = memory.training_examples(memory.contact_cases(
            atlas_root, cohort, archive, training=True, timings=timings))
        if len(x) != expected_train:
            raise ValueError("the archived complete T04 training origins changed")
        tick = perf_counter()
        fit = fit_residual_drifts if args.drift else fit_state_noise
        fitted, fit_log = fit(base, x[::FIT_SUBSAMPLE], y[::FIT_SUBSAMPLE],
            leads=memory.LEADS, seed=TRAIN_SEED, pairs=TRAIN_PAIRS, maxiter=TRAIN_MAXITER)
        if args.drift:
            timings["fit_drift_s"] = perf_counter() - tick
            models = {BASE: base, AFFINE: fitted["linear"], NONLINEAR: fitted["nonlinear"]}
        else:
            timings["fit_noise_s"] = perf_counter() - tick
            models = {BASE: base, CONSTANT: fitted["constant"], CONDITIONAL: fitted["conditional"]}
        print("T04 rollout refinement", fit_log, flush=True)
        # The checkpoint digest comes from the verified, locally produced reference artifact.
        direct = joblib.load(direct_path)
        rows = memory.evaluate(memory.contact_cases(atlas_root, cohort, archive, training=False, timings=timings),
                               models, direct, reference, timings)
        parity = verify_paired_replay(rows, archived)
        report = compare(rows, drift=args.drift)
    except Exception:
        coverage._write(paths["failure"], dict(config_sha256=digest, error=traceback.format_exc(),
                                             elapsed_s=perf_counter() - start, timings_s=dict(timings)))
        raise
    field = "drift_coefficients" if args.drift else "noise_coefficients"
    coefficients = {name: model.coefficients.tolist() for name, model in fitted.items()}
    coverage._write(paths["fit"], dict(config_sha256=digest, base=memory.serialized_state(base),
        training_windows=len(x), optimizer=fit_log, **{field: coefficients}))
    with paths["raw"].open("xb") as stream:
        with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as writer:
            writer.write(json.dumps(rows, allow_nan=False, separators=(",", ":")).encode())
    coverage._write(paths["summary"], dict(config_sha256=digest, fit_sha256=coverage._digest(paths["fit"]),
        raw_sha256=coverage._digest(paths["raw"]), failures=[], elapsed_s=perf_counter() - start,
        timings_s=dict(timings), reference_max_probability_delta=parity, **report))
    for track, groups in report["scores"].items():
        print(track, {k: round(v["macro_score"], 7) for k, v in groups["T04"].items()})


if __name__ == "__main__":
    main()
