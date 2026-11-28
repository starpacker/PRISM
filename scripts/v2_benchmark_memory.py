"""Compare memory at common observed histories on PRISM development tracks."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import tomllib

import numpy as np

from prism.v2.benchmark import benchmark_case, evaluate_case
from prism.v2.benchmark_protocols import load_protocols
from prism.v2.dynamics import TokenDynamics, generate, make_windows
from prism.v2.streaming_memory import StreamingMemory
from prism.v2.version import code_version
from scripts.v2_replay_benchmark import ROOT, load_series, task_for

SEEDS = (20261128, 20261129, 20261130)
BOOTSTRAP_SEED = 20261201
DEFAULT_PROTOCOLS = ("atlas-t01-p2", "atlas-t11-expanded-dev", "mdcath-t01-p4")


def arms_for(protocol):
    stride = protocol["stride_ns"]
    observed = protocol["observed_history_ns"]
    frames = round(observed / stride) + 1
    half_lives = (2 * stride, observed / 2, observed)
    return {
        "lag1": dict(kind="lag", history_frames=1, cached_scalars=1),
        "lag2": dict(kind="lag", history_frames=2, cached_scalars=2),
        "lag_long": dict(kind="lag", history_frames=max(protocol["retained_history_frames"])),
        **{f"stream_{half_life:g}ns": dict(kind="stream", history_frames=frames,
                                         cached_scalars=2, half_life_ns=half_life)
           for half_life in half_lives},
    }


def fit_models(training, protocol, arms, timings):
    stride = protocol["stride_ns"]
    n_observed = round(protocol["observed_history_ns"] / stride) + 1
    models, counts = {}, {}
    for q, traces in enumerate(zip(*training, strict=True)):
        blocks = [make_windows(series[:, None], n_observed) for series in traces]
        x, y = (np.concatenate([block[i] for block in blocks]) for i in (0, 1))
        counts[str(q)] = len(x)
        for name, arm in arms.items():
            tick = perf_counter()
            if arm["kind"] == "lag":
                model = TokenDynamics.fit(x[:, -arm["history_frames"]:], y, ridge=protocol["ridge"])
            else:
                model = StreamingMemory.fit(x, y, half_life_ns=arm["half_life_ns"],
                                            stride_ns=stride, ridge=protocol["ridge"])
            models[q, name] = model
            timings[f"fit/{name}"] += perf_counter() - tick
    return models, counts


def score_cases(protocol, models, arms, roots, timings):
    is_event = protocol["task_family"] == "T11"
    rows, identities = [], {}
    for track_id, track in protocol["tracks"].items():
        if track["status"] != "development":
            continue
        for rec in track["replicas"]:
            tick = perf_counter()
            values, n_ca, files = load_series(protocol, rec, roots)
            identities.update((f["path"], f) for f in files)
            timings["evaluation_load_projection"] += perf_counter() - tick
            for q, values_q in enumerate(values):
                task = task_for(protocol, q, n_ca, rec["temperature_k"])
                grid = protocol["window_grid"]
                starts = range(grid["first_end_frame"], len(values_q) - task.horizon_frames,
                               grid["spacing_frames"])
                for origin in starts:
                    case = benchmark_case(task, values_q, origin)
                    if case is None:
                        continue
                    for seed in SEEDS:
                        noise = np.random.SeedSequence([seed, rec["replica"], origin, q])
                        for name, arm in arms.items():
                            model = models[q, name]
                            negative = 0

                            def predict(prefix, steps):
                                nonlocal negative
                                initial = prefix[-arm["history_frames"]:, None]
                                started = perf_counter()
                                if arm["kind"] == "lag":
                                    paths = generate(model, initial, steps, protocol["rollout_samples"], noise)
                                else:
                                    paths = model.generate(initial, steps, protocol["rollout_samples"], noise)
                                timings[f"generate/{name}"] += perf_counter() - started
                                negative = int((paths < 0).sum())
                                return paths[:, :, 0]

                            score = evaluate_case(case, predict, survival=is_event)
                            rows.append(dict(track=track_id, system=rec["system"], cluster=rec["cluster"],
                                             replica=rec["replica"], task=q, origin=origin, seed=seed,
                                             arm=name, score=score, negative_samples=negative))
    return rows, identities


def summarize(rows, arms):
    grouped = defaultdict(list)
    cases = defaultdict(set)
    for row in rows:
        key = (row["track"], row["task"])
        grouped[key, row["cluster"], row["arm"]].append(row["score"])
        cases[key, row["arm"]].add((row["system"], row["replica"], row["origin"], row["seed"]))
    result = {}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for key in sorted({key for key, _, _ in grouped}):
        clusters = sorted({cluster for pair, cluster, _ in grouped if pair == key})
        scores = {}
        draws = rng.integers(0, len(clusters), size=(5000, len(clusters)))
        for name, arm in arms.items():
            if cases[key, name] != cases[key, "lag_long"]:
                raise ValueError(f"unpaired forecast cases for {key}, {name}")
            per_cluster = [np.mean(grouped[key, cluster, name]) for cluster in clusters]
            contrasts = {}
            for baseline in ("lag2", "lag_long"):
                diff = np.asarray(per_cluster) - [
                    np.mean(grouped[key, cluster, baseline]) for cluster in clusters
                ]
                contrasts[baseline] = [float(diff.mean()), *np.quantile(diff[draws].mean(axis=1), [.025, .975]).tolist()]
            cached = arm.get("cached_scalars", arm["history_frames"])
            scores[name] = dict(macro_score=float(np.mean(per_cluster)), cached_scalars=cached,
                                cached_state_bytes=8 * cached, score_minus=contrasts)
        result[f"{key[0]}:{key[1]}"] = dict(clusters=len(clusters), case_seed_count=len(cases[key, "lag_long"]),
                                           arms=scores)
    return result


def run(protocol, arms, roots):
    training, identities = [], {}
    timings = defaultdict(float)
    for track in protocol["tracks"].values():
        if track["status"] == "training":
            for rec in track["replicas"]:
                tick = perf_counter()
                values, _, files = load_series(protocol, rec, roots)
                identities.update((f["path"], f) for f in files)
                training.append(values)
                timings["train_load_projection"] += perf_counter() - tick
    models, counts = fit_models(training, protocol, arms, timings)
    rows, sources = score_cases(protocol, models, arms, roots, timings)
    identities.update(sources)
    return dict(id=protocol["id"], metric=protocol["metric"], rows=rows, files=list(identities.values()),
                training_windows=counts, seconds=dict(timings), summary=summarize(rows, arms))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", action="append")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    protocols = {p["id"]: p for p in load_protocols(ROOT)}
    selected = args.protocol or DEFAULT_PROTOCOLS
    roots = tomllib.loads((ROOT / "configs/local.toml").read_text())["paths"]
    version = code_version()
    config = dict(phase="development_memory", protocols={p: protocols[p] for p in selected},
                  arms={p: arms_for(protocols[p]) for p in selected}, seeds=SEEDS,
                  observation="common W for each protocol, train/eval origins shared by arms",
                  errors="lower is better; compute paired differences by canonical sequence cluster",
                  random_pairing="same seed per replica, origin and query across all arms",
                  bootstrap_seed=BOOTSTRAP_SEED, bootstrap_count=5000,
                  code=version)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    config_path = args.out.with_suffix(".config.json")
    with config_path.open("x") as stream:
        json.dump(config, stream, allow_nan=False, indent=2)
    output = dict(config_sha256=sha256(config_path.read_bytes()).hexdigest(), results=[], failures=[])
    for pid in selected:
        try:
            result = run(protocols[pid], config["arms"][pid], roots)
            output["results"].append(result)
            print(pid, len(result["rows"]), "scores", flush=True)
        except Exception as exc:
            output["failures"].append(dict(protocol=pid, type=type(exc).__name__, message=str(exc)))
            print(pid, type(exc).__name__, str(exc), flush=True)
    with args.out.open("x") as stream:
        json.dump(output, stream, allow_nan=False, separators=(",", ":"))
    if output["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
