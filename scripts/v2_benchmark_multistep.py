"""Refit compact dynamics with multi-lead training scores at fixed state size."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import tomllib

import numpy as np

from prism.v2.benchmark_protocols import load_protocols
from prism.v2.dynamics import TokenDynamics, make_windows
from prism.v2.multistep_memory import refine_streaming
from prism.v2.streaming_memory import StreamingMemory
from prism.v2.version import code_version
from scripts.v2_benchmark_memory import BOOTSTRAP_SEED, SEEDS, arms_for, score_cases, summarize
from scripts.v2_replay_benchmark import ROOT, load_series

# Chosen after the first development comparison. Confirmatory data remain sealed.
HALF_LIVES = {"atlas-t01-p2": 1.0, "atlas-t11-expanded-dev": 0.2, "mdcath-t01-p4": 2.0}
MAX_ITERATIONS = 70


def registered_arms(protocol):
    fixed = arms_for(protocol)
    half_life = HALF_LIVES[protocol["id"]]
    base = fixed[f"stream_{half_life:g}ns"]
    return dict(lag2=fixed["lag2"], lag_long=fixed["lag_long"],
                stream_one_step=base, stream_multi_step=base)


def fitted_state(model):
    transition = model.transition if isinstance(model, StreamingMemory) else model
    fitted = dict(history=transition.history, mean=transition.mean.tolist(), scale=transition.scale.tolist(),
                  coef=transition.coef.tolist(), noise=transition.noise.tolist(), ridge=transition.ridge)
    if isinstance(model, StreamingMemory):
        fitted.update(observed_frames=model.observed_frames, decay=model.decay)
    return fitted


def fit_targets(training, protocol, arms, leads, timings):
    stride = protocol["stride_ns"]
    h = arms["stream_one_step"]["history_frames"]
    horizon = protocol["horizon_frames"]
    window_step = protocol["training_window_step_frames"]
    ridge = protocol["ridge"]
    fitted, diagnostics = {}, {}
    for target, traces in enumerate(zip(*training, strict=True)):
        blocks = [make_windows(trace[:, None], h, horizon) for trace in traces]
        x, y = (np.concatenate([block[i][::window_step] for block in blocks]) for i in (0, 1))
        for arm_name in ("lag2", "lag_long"):
            started = perf_counter()
            h_lag = arms[arm_name]["history_frames"]
            fitted[target, arm_name] = TokenDynamics.fit(x[:, -h_lag:], y, ridge=ridge)
            timings[f"fit/{arm_name}"] += perf_counter() - started
        started = perf_counter()
        initial = StreamingMemory.fit(x, y, half_life_ns=arms["stream_one_step"]["half_life_ns"],
                                      stride_ns=stride, ridge=ridge)
        fitted[target, "stream_one_step"] = initial
        timings["fit/stream_one_step"] += perf_counter() - started
        started = perf_counter()
        refined, record = refine_streaming(initial, x, y, leads=leads, maxiter=MAX_ITERATIONS)
        timings["refine/stream_multi_step"] += perf_counter() - started
        fitted[target, "stream_multi_step"] = refined
        diagnostics[str(target)] = record
    return fitted, diagnostics


def run(protocol, arms, leads, roots):
    trajectories, sources = [], {}
    timings = defaultdict(float)
    for fold in protocol["tracks"].values():
        if fold["status"] != "training":
            continue
        for record in fold["replicas"]:
            started = perf_counter()
            values, _, files = load_series(protocol, record, roots)
            timings["load_train"] += perf_counter() - started
            trajectories.append(values)
            sources.update((file["path"], file) for file in files)

    fitted, diagnostics = fit_targets(trajectories, protocol, arms, leads, timings)
    rows, held_sources = score_cases(protocol, fitted, arms, roots, timings)
    sources.update(held_sources)
    summary = summarize(rows, arms)
    matches = defaultdict(dict)
    for row in rows:
        if row["arm"].startswith("stream_"):
            key = (row["track"], row["task"], row["cluster"], row["system"],
                   row["replica"], row["origin"], row["seed"])
            matches[key][row["arm"]] = row["score"]
    differences = defaultdict(list)
    for (track, target, cluster, *_), pair in matches.items():
        if len(pair) != 2:
            raise ValueError("unpaired one-step and multi-step forecasts")
        differences[f"{track}:{target}", cluster].append(pair["stream_multi_step"] - pair["stream_one_step"])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for group in summary:
        diff = np.array([np.mean(vals) for (key, _), vals in sorted(differences.items()) if key == group])
        draws = rng.integers(len(diff), size=(5000, len(diff)))
        summary[group]["multi_step_minus_one_step"] = [
            float(diff.mean()), *np.quantile(diff[draws].mean(axis=1), [.025, .975]).tolist()]
    checkpoints = {f"{target}:{name}": fitted_state(model) for (target, name), model in fitted.items()}
    return dict(id=protocol["id"], metric=protocol["metric"], rows=rows, summary=summary,
                train_refinement=diagnostics, fitted_state=checkpoints,
                files=list(sources.values()), seconds=dict(timings))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    roots = tomllib.loads((ROOT / "configs/local.toml").read_text())["paths"]
    protocols = {p["id"]: p for p in load_protocols(ROOT) if p["id"] in HALF_LIVES}
    arms = {pid: registered_arms(p) for pid, p in protocols.items()}
    leads = {pid: tuple(np.linspace(1, p["horizon_frames"], 6).round().astype(int).tolist())
             for pid, p in protocols.items()}
    paths = ("prism/v2/multistep_memory.py", "prism/v2/streaming_memory.py",
             "prism/v2/benchmark_scores.py", "prism/v2/dynamics.py", "prism/memory.py",
             "scripts/v2_benchmark_memory.py", "scripts/v2_benchmark_multistep.py",
             "scripts/v2_replay_benchmark.py")
    config = dict(code=code_version(), protocols=protocols, arms=arms, training_leads=leads,
                  max_iterations=MAX_ITERATIONS, rollout_seeds=SEEDS, bootstrap_seed=BOOTSTRAP_SEED,
                  source_sha256={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in paths},
                  objective="mean Gaussian CRPS of recursive scalar marginals on training trajectories",
                  fit_cases="all arms fit identical complete observed and future window origins")
    cfg = args.out.with_suffix(".config.json")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with cfg.open("x") as handle:
        json.dump(config, handle, allow_nan=False, indent=2)
    output = dict(config_sha256=sha256(cfg.read_bytes()).hexdigest(), results=[], failures=[])
    for pid, protocol in protocols.items():
        try:
            result = run(protocol, arms[pid], leads[pid], roots)
            output["results"].append(result)
            print(pid, len(result["rows"]), "scores", result["train_refinement"], flush=True)
        except Exception as exc:
            output["failures"].append(dict(protocol=pid, type=type(exc).__name__, message=str(exc)))
            print(pid, type(exc).__name__, str(exc), flush=True)
    with args.out.open("x") as handle:
        json.dump(output, handle, allow_nan=False, separators=(",", ":"))
    if output["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
