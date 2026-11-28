"""Fit volatility memory on the registered T07 training replicas and compare held tracks."""

from argparse import ArgumentParser
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib
import traceback

import numpy as np

from prism.v2.volatility_memory import fit_volatility_noise
from scripts import v2_benchmark_mdcath_t07 as coverage
from scripts import v2_benchmark_mdcath_t07_controls as controls
from scripts import v2_benchmark_mdcath_t07_replica as replica
from scripts.v2_benchmark_fastfolding_transfer import archive_state, restore_state


REPLICA_REFERENCE = coverage.DEST / "mdcath_t07_replica_v2"
VOLATILITY_SEEDS = (20261214, 20261215)
PAIRS = 16
ITERATIONS = 32
TEMPERATURE = .12
EVENT_LEADS = (3, 4, 8, 12, 16)
BASE = "target_stream2_refined"


def soft_count_boundary(size):
    """Boundary between the last below-threshold count and the first accepted count."""
    count = np.ceil(coverage.THRESHOLD * size)
    return float(np.log(count) - np.log(size + 1 - count))


def load_scored_reference(prefix, parents, *, held_replica=False):
    extensions = (".config.json", ".summary.json", ".raw.json.gz")
    if held_replica:
        extensions += (".coverage.json",)
    names = {ext: prefix.with_suffix(ext) for ext in extensions}
    hashes = {ext: coverage._digest(path) for ext, path in names.items()}
    config, score = (json.loads(names[ext].read_bytes()) for ext in (".config.json", ".summary.json"))
    if (score["failures"] or score["config_sha256"] != hashes[".config.json"]
            or score["raw_sha256"] != hashes[".raw.json.gz"]):
        raise ValueError("the archived T07 scored reference changed")
    registered = None
    if held_replica:
        registered = json.loads(names[".coverage.json"].read_bytes())
        if (config["parents"] != parents or score["coverage_sha256"] != hashes[".coverage.json"]
                or registered["config_sha256"] != hashes[".config.json"] or score["fitted_on_evaluation"]
                or config["track"] != replica.TRACK or config["raw_replica_index"] != replica.REPLICA):
            raise ValueError("the replica reference differs from the frozen model or label registry")
    with gzip.open(names[".raw.json.gz"], "rt") as stream:
        rows = json.load(stream)
    return rows, registered, {str(path.relative_to(coverage.ROOT)): hashes[ext] for ext, path in names.items()}


def fit_models(examples, rollout, horizon, timings):
    windows = defaultdict(list)
    for source, region, values, _, (origins, history, onsets) in examples:
        if source["track"] != "train" or source["replica"] not in (0, 1):
            raise ValueError("T07 volatility may only be fit on registered training replicas 0 and 1")
        if not len(origins):
            continue
        size = len(region["residues"])
        future = values[origins[:, None] + np.arange(1, horizon + 1)]
        confirmation = np.array([horizon + 1 if onset is None else int(onset - origin) + coverage.DWELL - 1
                                 for origin, onset in zip(origins, onsets, strict=True)])
        windows[source["temperature_k"], region["code"]].append((controls.encode_loss(history, size)[..., None],
            controls.encode_loss(future, size)[..., None], confirmation, np.full(len(origins), soft_count_boundary(size))))
    models, diagnostics, counts = {}, {}, {}
    for (temp, code), sets in sorted(windows.items()):
        base = rollout[temp, code, controls.STREAMS[-1]]
        history, future, confirmation, threshold = (np.concatenate(items) for items in zip(*sets, strict=True))
        models[temp, code] = {BASE: base}
        group = f"{temp}:{code}"
        counts[group] = len(history)
        for seed in VOLATILITY_SEEDS:
            started = perf_counter()
            fitted, trace = fit_volatility_noise(base, history, future, confirmation, np.ones(len(history)),
                log_threshold=threshold, path_leads=controls.REFINE_LEADS, event_leads=EVENT_LEADS,
                temperature=TEMPERATURE, dwell=coverage.DWELL, pairs=PAIRS, seed=seed, maxiter=ITERATIONS)
            timings[f"fit_volatility_{seed}_s"] += perf_counter() - started
            models[temp, code].update((f"{name}_{seed}", model) for name, model in fitted.items())
            diagnostics[f"{group}:{seed}"] = trace
    if set(models) != {(temp, code) for temp, code, mode in rollout if mode == controls.STREAMS[-1]}:
        raise ValueError("a frozen temperature or query type was not trained")
    return models, diagnostics, counts


def forecast(history, size, windows, models, horizon, timings):
    tick = perf_counter()
    encoded = controls.encode_loss(history, size)[..., None]
    keys = [int.from_bytes(sha256(json.dumps(key).encode()).digest()[:4], "little") for key in windows]
    timings["prepare_prefix_s"] += perf_counter() - tick
    result = defaultdict(list)
    for seed in controls.SEEDS:
        tick = perf_counter()
        noise = np.stack([np.random.default_rng(np.random.SeedSequence([seed, key])).normal(
            size=(horizon, controls.SAMPLES, 1)) for key in keys]).swapaxes(1, 2)
        timings["innovations_s"] += perf_counter() - tick
        for name, model in models.items():
            tick = perf_counter()
            result[name].append(controls.event_probabilities(model.generate_batch(encoded, noise), size))
            timings[f"rollout_readout_{name}_s"] += perf_counter() - tick
    return {name: np.stack(values, axis=1) for name, values in result.items()}


def window_identity(row):
    return tuple(row[key] for key in (*controls.IDENTITY, "query", "origin"))


def evaluate(examples, archive, models, horizon, timings):
    prior = {window_identity(row): row for row in archive}
    if len(prior) != len(archive):
        raise ValueError("duplicate archived T07 windows")
    actual = []
    for source, region, _, _, (origins, history, onsets) in examples:
        if not len(origins):
            continue
        group = source["temperature_k"], region["code"]
        prefix = tuple(source[key] for key in controls.IDENTITY)
        keys = [(*prefix, region["query"], int(origin)) for origin in origins]
        prediction = forecast(history, len(region["residues"]), keys, models[group], horizon, timings)
        expected = [prior.pop(key) for key in keys]
        for row, old in zip(controls.score_forecasts(source, region, origins, history, onsets, prediction), expected, strict=True):
            if (row["event_lead"] != old["event_lead"] or row["history"] != old["history"]
                    or row["probabilities"][BASE] != old["probabilities"][BASE]):
                raise ValueError(f"T07 baseline replay changed for {window_identity(row)}")
            row["scores"] = {**old["scores"], **row["scores"]}
            row["probabilities"] = {**old["probabilities"], **row["probabilities"]}
            actual.append(row)
    if prior:
        raise ValueError("new T07 score missed archived windows")
    return actual


def summarize(rows, registered, temperatures, track):
    stats = controls.summarize(rows, registered, temperatures, track=track)
    rng = np.random.default_rng(controls.scoring.BOOTSTRAP_SEED)
    for group in stats.values():
        arms = group["scores"]["T07"]
        n = arms[BASE]["clusters"]
        indices = rng.integers(n, size=(5000, n))
        for seed in VOLATILITY_SEEDS:
            for mode in ("prefix_volatility", "rolling_volatility"):
                name = f"{mode}_{seed}"
                contrasts = (BASE, f"refit_constant_{seed}", "direct_hgb3")
                if mode == "rolling_volatility":
                    contrasts += (f"prefix_volatility_{seed}",)
                for other in contrasts:
                    delta = np.asarray(arms[name]["cluster_scores"]) - arms[other]["cluster_scores"]
                    group["paired"][f"{name}-{other}"] = dict(mean=float(delta.mean()),
                        ci95=np.quantile(delta[indices].mean(axis=1), [.025, .975]).tolist())
    return stats


def replay(root, protocol, domains, rows, models, horizon, width):
    by_domain = {(case["track"], case["system"]): case for case in domains}
    selected, evidence, timings = set(), [], defaultdict(float)
    for row in rows:
        check = row["track"], row["temperature_k"]
        if check in selected:
            continue
        selected.add(check)
        domain = dict(by_domain[row["track"], row["system"]], replicas=[row["replica"]])
        limited = dict(protocol, temperatures=[row["temperature_k"]])
        ((source, dssp),) = list(coverage.native_series(root, domain, limited))
        region = next(q for q in domain["queries"] if q["query"] == row["query"] and not q["heldout_query"])
        values = coverage.regional_loss(dssp, region)
        keep = values[row["origin"] - width + 1:row["origin"] + 1][None]
        identity = window_identity(row)
        group = source["temperature_k"], region["code"]
        predicted = forecast(keep, row["region_size"], [identity], models[group], horizon, timings)
        if keep[0].tolist() != row["history"] or any(p[0].tolist() != row["probabilities"][name]
                                                      for name, p in predicted.items()):
            raise ValueError(f"independent T07 prefix replay changed for {identity}")
        evidence.append(dict(window=identity, probabilities=sum(p.shape[1] for p in predicted.values()), max_delta=0.))
    return dict(windows=evidence, timings_s=dict(timings))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    paths = {name: args.out.with_suffix(f".{ext}") for name, ext in (("config", "config.json"), ("fit", "fit.json"),
        ("raw", "raw.json.gz"), ("replay", "replay.json"), ("summary", "summary.json"), ("failure", "failure.json"))}
    if any(p.exists() for p in paths.values()):
        raise FileExistsError(args.out)
    protocol, registered, parents = controls.load_inputs()
    rollout, _, _ = replica.load_checkpoint(protocol, parents)
    held_domains = replica.replica_domains(protocol, registered)
    unseen, _, unseen_hashes = load_scored_reference(replica.CHECKPOINT, parents)
    held, replica_labels, replica_hashes = load_scored_reference(REPLICA_REFERENCE, parents, held_replica=True)
    width, horizon = coverage.window_grid(protocol)
    code = ("scripts/v2_benchmark_mdcath_t07_volatility.py", "scripts/v2_benchmark_mdcath_t07_controls.py",
        "scripts/v2_benchmark_mdcath_t07_replica.py", "scripts/v2_benchmark_mdcath_t07.py",
        "scripts/v2_benchmark_fastfolding_transfer.py", "scripts/v2_benchmark_atlas_contact_memory.py",
        "prism/v2/volatility_memory.py", "prism/v2/streaming_memory.py", "prism/v2/rollout_training.py",
        "prism/v2/multistep_memory.py", "prism/v2/state_dependent_noise.py", "prism/v2/dynamics.py", "prism/instability_data.py")
    config = dict(schema="prism-mdcath-t07-volatility-v1", parents={**parents, **unseen_hashes, **replica_hashes},
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_sha256={path: coverage._digest(coverage.ROOT / path) for path in code},
        metric=protocol["metric"], label=protocol["label"], stride_ns=protocol["stride_ns"], observed_frames=width,
        forecast_frames=horizon, state_scalars=dict(refit_constant=2, prefix_volatility=3, rolling_volatility=3),
        role="native DSSP coverage protocol; train index 0/1; held index 2 and unseen proteins scored separately",
        train=dict(warm_start=BASE, path_leads=controls.REFINE_LEADS, event_leads=EVENT_LEADS,
            event_boundary="region-specific encoded boundary between consecutive residue counts", temperature=TEMPERATURE,
            training_seeds=VOLATILITY_SEEDS, pairs=PAIRS, maxiter=ITERATIONS), evaluation_seeds=controls.SEEDS,
        evaluation_samples=controls.SAMPLES, workers=args.workers)
    coverage._write(paths["config"], config)
    digest = coverage._digest(paths["config"])
    print(paths["config"], digest, flush=True)
    root = Path(tomllib.loads((coverage.ROOT / "configs/local.toml").read_text())["paths"]["mdcath"])
    start, timings = perf_counter(), defaultdict(float)

    def run(spec, labels, role):
        return controls.cases(root, spec, labels, track=role, workers=args.workers, timings=timings)

    try:
        models, trace, counts = fit_models(run(protocol, registered, "train"), rollout, horizon, timings)
        print("registered training windows", counts, flush=True)
        unseen_rows = evaluate(run(protocol, registered, controls.DEVELOPMENT), unseen, models, horizon, timings)
        held_rows = evaluate(run(dict(protocol, domains=held_domains), replica_labels, replica.TRACK), held, models, horizon, timings)
        by_track = {controls.DEVELOPMENT: summarize(unseen_rows, registered["summary"], protocol["temperatures"], controls.DEVELOPMENT),
                    replica.TRACK: summarize(held_rows, replica_labels["summary"], protocol["temperatures"], replica.TRACK)}
        rows = unseen_rows + held_rows
        fit = {f"{temp}:{code}": {name: archive_state(m) for name, m in arms.items()} for (temp, code), arms in models.items()}
        coverage._write(paths["fit"], dict(config_sha256=digest, models=fit, training_windows=counts, fits=trace))
        saved = json.loads(paths["fit"].read_bytes())["models"]
        restored = {}
        for key, arms in saved.items():
            temp, code = key.split(":")
            restored[int(temp), code] = {name: restore_state(state) for name, state in arms.items()}
        checked = replay(root, protocol, [*protocol["domains"], *held_domains], rows, restored, horizon, width)
        coverage._write(paths["replay"], dict(config_sha256=digest, fit_sha256=coverage._digest(paths["fit"]), failures=[], **checked))
        with paths["raw"].open("xb") as stream:
            with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as writer:
                writer.write(json.dumps(rows, allow_nan=False, separators=(",", ":")).encode())
        coverage._write(paths["summary"], dict(config_sha256=digest, fit_sha256=coverage._digest(paths["fit"]),
            raw_sha256=coverage._digest(paths["raw"]), replay_sha256=coverage._digest(paths["replay"]), failures=[],
            elapsed_s=perf_counter() - start, timings_s=dict(timings), by_track=by_track))
    except Exception:
        coverage._write(paths["failure"], dict(config_sha256=digest, error=traceback.format_exc(), timings_s=dict(timings)))
        raise
    print(paths["summary"], len(rows), "frozen T07 windows", flush=True)


if __name__ == "__main__":
    main()
