"""Replay the frozen compact T07 models on held-out mdCATH replica index 2."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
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
from prism.v2.streaming_memory import StreamingMemory
from scripts import v2_benchmark_mdcath_t07 as coverage
from scripts import v2_benchmark_mdcath_t07_controls as controls


TRACK = "validation_replica"
REPLICA = 2
CHECKPOINT = coverage.DEST / "mdcath_t07_compact_memory_v1"
CHECKPOINT_HASHES = ("d6174b53f9f04950f23a9ff58be083538eae96d97bda4ab80746187e0c918c81",
                     "eb920df27875cf34dcff9ed99c8d15077e965fe4de798e5ad97688f72ab1f108")


def replica_domains(protocol, registered):
    """Extend only the already registered training systems to a fresh replica."""
    training = [domain for domain in protocol["domains"] if domain["track"] == "train"]
    groups = {domain["cluster"] for domain in training}
    if (not training or len(training) != len(groups) or groups != set(protocol["groups"]["train"])
            or groups & set(protocol["groups"][controls.DEVELOPMENT])):
        raise ValueError("held replicas must come from the frozen training sequence groups")
    seen = {(row["system"], row["temperature_k"], row["replica"]) for row in registered["rows"]}
    for domain in training:
        if REPLICA in domain["replicas"] or any((domain["system"], temp, REPLICA) in seen
                                                 for temp in protocol["temperatures"]):
            raise ValueError(f"replica {REPLICA} already used on {domain['system']}")
    return [dict(domain, track=TRACK, replicas=[REPLICA]) for domain in training]


def load_checkpoint(protocol, parents):
    config, summary, fit, direct = (CHECKPOINT.with_suffix(suffix) for suffix in
                                    (".config.json", ".summary.json", ".fit.json", ".direct.joblib"))
    hashes = {path: coverage._digest(path) for path in (config, summary, fit, direct)}
    cfg, score, weights = (json.loads(path.read_bytes()) for path in (config, summary, fit))
    if ((hashes[config], hashes[summary]) != CHECKPOINT_HASHES or score["failures"]
            or hashes[config] != score["config_sha256"] or hashes[config] != weights["config_sha256"]
            or hashes[fit] != score["fit_sha256"] or hashes[direct] != weights["direct_sha256"]
            or any(cfg["parents"].get(name) != digest for name, digest in parents.items())
            or cfg["schema"] != "prism-mdcath-t07-compact-v1"
            or (cfg["history_frames"], cfg["horizon_frames"]) != coverage.window_grid(protocol)
            or tuple(cfg["seeds"]) != controls.SEEDS or cfg["samples_per_seed"] != controls.SAMPLES):
        raise ValueError("the frozen compact dynamics and controls changed")
    parents.update({str(path.relative_to(coverage.ROOT)): h for path, h in hashes.items()})
    rollout = {}
    for key, record in weights["dynamics"].items():
        temp, code, mode = key.split(":")
        params = {k: np.asarray(record[k]) for k in ("mean", "scale", "coef", "noise")}
        transition = TokenDynamics(record["history"], **params, ridge=record["ridge"])
        if mode in controls.STREAMS:
            stream = StreamingMemory(transition, record["observed_frames"], record["decay"])
            if record["persistent_scalars"] != stream.cached_scalars or stream.cached_scalars != 2:
                raise ValueError("the frozen streaming state budget changed")
            rollout[int(temp), code, mode] = stream
        else:
            rollout[int(temp), code, int(mode)] = transition
    climatology = {}
    for key, rate in weights["train_climatology"].items():
        temp, code = key.split(":")
        climatology[int(temp), code] = rate
    # These are local, digest-checked checkpoints produced by the frozen training run.
    return rollout, joblib.load(direct), climatology


def forecast_before_labels(values, starts, width, horizon, predict):
    """Pass only eligible prefixes to a predictor, then label their true futures."""
    starts = np.asarray(starts, dtype=int)
    if np.any(starts < width - 1) or np.any(np.diff(starts) <= 0):
        raise ValueError("held-replica origins require ordered complete observed histories")
    complete = starts[starts + horizon < len(values)]
    history = values[complete[:, None] - width + 1 + np.arange(width)]
    if not np.isfinite(history).all():
        raise ValueError("a registered T07 prefix is nonfinite")
    eligible = history[:, -1] < coverage.THRESHOLD
    origins, history = complete[eligible], history[eligible]
    predictions = predict(origins, history) if len(origins) else {}
    labels = coverage.event_labels(values, starts.tolist(), horizon)
    if origins.tolist() != labels["eligible_origins"]:
        raise ValueError("the held-replica eligibility differs from the registered Brier labeler")
    onset_frames = dict(labels["positive_onset_frames"])
    return labels, origins, history, [onset_frames.get(i) for i in origins], predictions


def evaluate(root, protocol, domains, models, *, workers, timings):
    width, horizon = coverage.window_grid(protocol)
    rollout, direct, climatology = models

    def read(domain):
        start = perf_counter()
        series = list(coverage.native_series(root, domain, protocol))
        return domain, series, perf_counter() - start

    trajectory_rows, scores = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for domain, series, elapsed in pool.map(read, domains):
            timings["native_file_read_worker_s"] += elapsed
            for source, dssp in series:
                if source["track"] != TRACK or source["replica"] != REPLICA:
                    raise ValueError("the source is not from the frozen replica holdout")
                starts = coverage.origin_grid(protocol, TRACK, len(dssp))
                key = tuple(source[k] for k in controls.IDENTITY)
                queries = []
                for region in domain["queries"]:
                    if region["heldout_query"]:
                        continue
                    tick = perf_counter()
                    values = coverage.regional_loss(dssp, region)
                    timings["regional_projection_s"] += perf_counter() - tick

                    def predict(origins, history):
                        windows = [(*key, region["query"], int(origin)) for origin in origins]
                        return controls.forecast(history, len(region["residues"]), region["code"],
                            source["temperature_k"], windows, horizon=horizon, rollout=rollout,
                            direct=direct, climatology=climatology, timings=timings)

                    tick = perf_counter()
                    labels, origins, history, onsets, probabilities = forecast_before_labels(
                        values, starts, width, horizon, predict)
                    queries.append(dict(labels, query=region["query"], code=region["code"], candidate_origins=len(starts)))
                    scores.extend(controls.score_forecasts(source, region, origins, history, onsets, probabilities))
                    timings["label_and_score_including_inference_s"] += perf_counter() - tick
                trajectory_rows.append(dict(source, queries=queries))
    identities = {tuple(row[k] for k in controls.IDENTITY) for row in trajectory_rows}
    expected = {(TRACK, d["cluster"], d["system"], t, REPLICA) for d in domains for t in protocol["temperatures"]}
    if identities != expected or len(identities) != len(trajectory_rows):
        raise ValueError("held source identities differ from the frozen replica cohort")
    return trajectory_rows, scores


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    paths = {name: args.out.with_suffix(suffix) for name, suffix in (("config", ".config.json"),
        ("coverage", ".coverage.json"), ("raw", ".raw.json.gz"), ("summary", ".summary.json"), ("failure", ".failure.json"))}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError(args.out)
    protocol, registered, parents = controls.load_inputs()
    domains = replica_domains(protocol, registered)
    models = load_checkpoint(protocol, parents)
    width, horizon = coverage.window_grid(protocol)
    code = ("scripts/v2_benchmark_mdcath_t07_replica.py", "scripts/v2_benchmark_mdcath_t07_controls.py",
            "scripts/v2_benchmark_mdcath_t07.py", "scripts/v2_benchmark_atlas_controls.py", "prism/v2/dynamics.py",
            "prism/v2/streaming_memory.py", "prism/memory.py", "prism/instability_data.py", "prism/data.py")
    config = dict(schema="prism-mdcath-t07-replica-v1", parents=parents,
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_sha256={name: coverage._digest(coverage.ROOT / name) for name in code},
        track=TRACK, raw_replica_index=REPLICA, models_refitted=False,
        shared_training_systems=len(domains), scope="same training proteins, replica excluded from these model fits",
        observed_frames=width, forecast_frames=horizon, stride_ns=protocol["stride_ns"],
        origins=protocol["validation_origins"], temperatures=protocol["temperatures"],
        label=protocol["label"], coverage_gate=protocol["coverage_gate"], domains=domains,
        metric=protocol["metric"], seeds=controls.SEEDS, samples_per_seed=controls.SAMPLES,
        bootstrap_seed=controls.scoring.BOOTSTRAP_SEED, workers=args.workers)
    coverage._write(paths["config"], config)
    digest = coverage._digest(paths["config"])
    print(paths["config"], digest, flush=True)
    root = Path(tomllib.loads((coverage.ROOT / "configs/local.toml").read_text())["paths"]["mdcath"])
    timings = defaultdict(float)
    start = perf_counter()
    try:
        coverage_rows, scores = evaluate(root, protocol, domains, models, workers=args.workers, timings=timings)
        counts = coverage.summarize(coverage_rows)
        gate = protocol["coverage_gate"]
        for row in counts.values():
            row["coverage_gate_met"] = (row["positive_clusters"] >= gate["min_positive_clusters"]
                                        and row["distinct_region_episodes"] >= gate["min_distinct_region_episodes"])
        summary = controls.summarize(scores, counts, protocol["temperatures"], track=TRACK)
        coverage._write(paths["coverage"], dict(config_sha256=digest, rows=coverage_rows, summary=counts))
        with paths["raw"].open("xb") as stream:
            with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as writer:
                writer.write(json.dumps(scores, allow_nan=False, separators=(",", ":")).encode())
        coverage._write(paths["summary"], dict(config_sha256=digest, coverage_sha256=coverage._digest(paths["coverage"]),
            raw_sha256=coverage._digest(paths["raw"]), elapsed_s=perf_counter() - start, failures=[],
            fitted_on_evaluation=False, timings_s=dict(timings), by_temperature=summary))
    except Exception:
        coverage._write(paths["failure"], dict(config_sha256=digest, error=traceback.format_exc(),
                                             elapsed_s=perf_counter() - start, timings_s=dict(timings)))
        raise
    for temp, group in summary.items():
        print(temp, group["coverage"], {k: round(v["macro_score"], 6) for k, v in group["scores"]["T07"].items()})


if __name__ == "__main__":
    main()
