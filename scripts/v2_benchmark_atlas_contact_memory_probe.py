"""Measure T04 information loss from compressing the allowed target history."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import subprocess
import time
import tomllib
import traceback

import joblib
import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import HistGradientBoostingClassifier

from prism.v2.operators import execute
from prism.v2.streaming_memory import _encode
from scripts import v2_benchmark_atlas_contact_memory as memory
from scripts import v2_benchmark_atlas_context as context
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_benchmark_atlas_context_sampling import load_checkpoint
from scripts.v2_benchmark_atlas_passage import load_r3_scores, training_windows
from scripts.v2_benchmark_atlas_r3_scores import load_registry, restore_controls
from scripts.v2_replay_atlas_context import load_prefix


ROUTES = ("hgb_last1", "hgb_ema2", "hgb_velocity2", "hgb_rms2", "hgb_ema_rms3")


def memory_features(history, decay):
    """Summarize the legal observations in log-distance units."""
    values = np.asarray(history)[:, :, 0]
    ema = _encode(history, (decay,))[:, :, 0]
    difference = np.diff(values, axis=1)
    rms = np.sqrt((difference**2).mean(axis=1))
    last = values[:, -1]
    return dict(direct_hgb=values, hgb_last1=last[:, None], hgb_ema2=ema,
                hgb_velocity2=np.column_stack((last, difference[:, -1])), hgb_rms2=np.column_stack((last, rms)),
                hgb_ema_rms3=np.column_stack((ema, rms)))


def predict(history, kind, models, decay, timings):
    tick = time.perf_counter()
    x = memory_features(history, decay)
    timings["summarize_prefix_s"] += time.perf_counter() - tick
    probabilities = {}
    for name, by_kind in models.items():
        tick = time.perf_counter()
        probabilities[name] = by_kind[kind].predict_proba(x[name])[:, 1]
        timings[f"predict_{name}_s"] += time.perf_counter() - tick
    return probabilities


def evaluate(cases, reference, models, decay, timings):
    prior = {controls._window_key(r): r for r in reference if r["family"] == "T04"}
    rows, parity = [], 0.
    for identity, kind, task, encoded, risk in cases:
        if not risk:
            continue
        origins = np.array([r["start"] for r in risk])
        history = encoded[origins[:, None] + np.arange(1 - task.protocol.history_frames, 1)]
        probabilities = predict(history, kind, models, decay, timings)
        for i, window in enumerate(risk):
            row = dict(identity, family="T04", kind=kind, query=task.id, origin=window["start"],
                       event_lead=window["event_lead"])
            saved = prior.pop(controls._window_key(row))
            if saved["event_lead"] != row["event_lead"]:
                raise ValueError("memory probe event differs from the frozen label")
            y = row["event_lead"] is not None
            p = {name: float(value[i]) for name, value in probabilities.items()}
            scores = {name: float((value - y)**2) for name, value in p.items()}
            delta = abs(scores["direct_hgb"] - saved["scores"]["direct_hgb"])
            if delta > 1e-12:
                raise ValueError("restored 21-frame HGB scores differ from baseline")
            parity = max(parity, delta)
            scores.update((name, saved["scores"][name]) for name in ("target_stream", "target_history_var", "train_climatology"))
            rows.append(dict(row, probabilities=p, scores=scores))
    if prior:
        raise ValueError("memory probe has unscored frozen windows")
    return rows, parity


def summarize(rows):
    scores = controls.summarize(rows)
    rng = np.random.default_rng(controls.BOOTSTRAP_SEED)
    paired = {}
    for track, groups in sorted(scores.items()):
        paired[track] = {}
        for family, arms in sorted(groups.items()):
            n = arms["direct_hgb"]["clusters"]
            draws = rng.integers(n, size=(5000, n))
            names = [(arm, other) for arm in ROUTES for other in ("direct_hgb", "target_stream")]
            names += [(arm, "hgb_ema2") for arm in ("hgb_last1", "hgb_velocity2", "hgb_rms2", "hgb_ema_rms3")]
            paired[track][family] = {}
            for name, other in names:
                d = np.asarray(arms[name]["cluster_scores"]) - arms[other]["cluster_scores"]
                paired[track][family][f"{name}-{other}"] = dict(mean=float(d.mean()),
                    ci95=np.quantile(d[draws].mean(axis=1), [.025, .975]).tolist())
    return dict(scores=scores, paired=paired)


def replay(atlas_root, cohort, rows, models, config):
    cases = {controls._case_key(case): case for case in cohort["cases"]}
    seen, checks = Counter(), []
    for row in rows:
        bucket = row["track"], row["kind"]
        if seen[bucket] >= 2:
            continue
        seen[bucket] += 1
        key = controls._case_key(row)
        _, task, observed, _, replica, _ = load_prefix(atlas_root, cases[key], row, config)
        observations = controls.encode("T04", execute(task.observable, observed))[None]
        timing = defaultdict(float)
        probabilities = predict(observations, row["kind"], models, config["decay"], timing)
        delta = max(abs(value[0] - row["probabilities"][name]) for name, value in probabilities.items())
        if delta > 1e-12 or coverage._tag(replica.path) != cases[key]["xtc_stat"]:
            raise ValueError("prefix-only HGB replay differs from the prediction archive")
        checks.append(dict(identity=controls._window_key(row), max_probability_delta=float(delta), timings_s=dict(timing)))
    return checks


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--r3-registry", type=Path, required=True)
    parser.add_argument("--r3-scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = {name: args.out.with_suffix(f".{ext}") for name, ext in (("config", "config.json"),
        ("fit", "fit.joblib"), ("raw", "raw.json.gz"), ("summary", "summary.json"),
        ("replay", "replay.json"), ("failure", "failure.json"))}
    if any(p.exists() for p in paths.values()):
        raise FileExistsError(args.out)
    parent, fit, _, prior, checkpoint = load_checkpoint(args.source)
    lock, r3_labels, registry = load_registry(args.r3_registry, checkpoint)
    r3_rows, third = load_r3_scores(args.r3_scores, registry, checkpoint)
    cohort, archive, reference, parents = context.load_inputs()
    context.add_direct_comparator(reference, parents)
    if parents != parent["parents"] or parents != lock["parents"]:
        raise ValueError("memory probe cohort or baseline fingerprints changed")
    _, direct_hgb, baseline = restore_controls(reference)
    cohort["cases"] += lock["cases"]
    archive["rows"] += r3_labels["rows"]
    atlas_root = Path(tomllib.loads((coverage.ROOT / "configs/local.toml").read_text())["paths"]["atlas"])
    decay = fit["dynamics"]["distance:target"]["decay"]
    code = dict.fromkeys((*parent["code_sha256"], "scripts/v2_benchmark_atlas_contact_memory_probe.py",
        "scripts/v2_benchmark_atlas_passage.py", "scripts/v2_benchmark_atlas_contact_memory.py",
        "scripts/v2_benchmark_atlas_r3_scores.py"))
    config = dict(schema="prism-atlas-t04-history-probe-v1", parents={**parents, **baseline},
        checkpoints={**checkpoint, **registry, **third}, code_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True).strip(),
        code_sha256={f: coverage._digest(coverage.ROOT / f) for f in code},
        stride_ns=parent["stride_ns"], W_ns=parent["W_ns"], prediction_ns=parent["prediction_ns"],
        decay=decay, training=dict(track="R1 eligible risk windows", hgb=memory.DIRECT_CONFIG, sklearn=sklearn_version),
        features=dict(hgb_last1="current", hgb_ema2="exact slow generator summary and current",
                      hgb_velocity2="current and last step change", hgb_rms2="current and RMS of all step changes",
                      hgb_ema_rms3="generator state and RMS of all step changes", direct_hgb="frozen 21 log distances"),
        metric="registered 5 ns first passage Brier; direct predictive probes without generated paths")
    coverage._write(paths["config"], config)
    digest = coverage._digest(paths["config"])
    print(paths["config"], digest, flush=True)
    start = time.perf_counter()
    timings = defaultdict(float)
    try:
        (observed, _, _, _), training = training_windows(memory.contact_cases(
            atlas_root, cohort, archive, training=True, timings=timings))
        if Counter(r["kind"] for r in training) != {"formation": 831, "break": 489}:
            raise ValueError("memory probe training denominators changed")
        kind = np.asarray([r["kind"] for r in training])
        outcomes = np.asarray([r["event_lead"] is not None for r in training])
        features = memory_features(observed, decay)
        models = {"direct_hgb": direct_hgb}
        for arm in ROUTES:
            tick = time.perf_counter()
            models[arm] = {}
            for direction in ("formation", "break"):
                subset = kind == direction
                models[arm][direction] = HistGradientBoostingClassifier(**memory.DIRECT_CONFIG).fit(
                    features[arm][subset], outcomes[subset])
            timings[f"fit_{arm}_s"] = time.perf_counter() - tick
        rows, parity = evaluate(memory.contact_cases(atlas_root, cohort, archive, training=False, timings=timings),
                                [*prior["rows"], *r3_rows], models, decay, timings)
        summary = summarize(rows)
        joblib.dump(models, paths["fit"], compress=3)
        evidence = replay(atlas_root, cohort, rows, joblib.load(paths["fit"]), config)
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
        full_history_score_max_delta=parity, timings_s=dict(timings), **summary))
    print(paths["summary"], coverage._digest(paths["summary"]), f"{len(rows)} windows, {len(evidence)} prefixes replayed")


if __name__ == "__main__":
    main()
