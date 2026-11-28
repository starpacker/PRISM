"""Replay registered development windows with common path scoring.

Use only previously open train/development replicas. Original result files
are inputs for verification and never overwritten.
"""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import tomllib

import h5py
import numpy as np

from prism import data
from prism.v2 import atlas
from prism.v2.benchmark import benchmark_case, evaluate_case
from prism.v2.benchmark_protocols import iter_reference_scores, load_protocols
from prism.v2.dynamics import TokenDynamics, generate, make_windows
from prism.v2.operators import execute, gyration
from prism.v2.taskspec import parse_task
from prism.v2.version import code_version

ROOT = Path(__file__).resolve().parents[1]


def file_identity(path):
    stat = Path(path).stat()
    return dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def load_series(protocol, record, roots):
    system, rep = record["system"], record["replica"]
    if protocol["dataset"] == "ATLAS":
        replica, = atlas.discover(roots["atlas"], [system], (rep,))
    else:
        path = record.get("path") or Path(roots["mdcath"]) / f"mdcath_dataset_{system}.h5"
        source = record.get("source")
        if source and file_identity(path) != source:
            raise ValueError(f"source changed for {system}")
        replica = data.inspect_mdcath(path, record["temperature_k"], rep)
    if replica.system != system:
        raise ValueError(f"wrong source system for {system}")
    grid = protocol["stride_ns"] / replica.dt_ns
    if round(grid) < 1 or not np.isclose(grid, round(grid), atol=1e-8, rtol=0):
        raise ValueError(f"sampling grid mismatch for {system}")
    indices = np.arange(0, replica.n_frames, round(grid))
    source_frames = protocol["window_grid"].get("source_frames")
    if source_frames is not None:
        if len(indices) < source_frames:
            raise ValueError(f"source shorter than declared for {system}")
        indices = indices[:source_frames]

    files = {str(p): file_identity(p) for p in {replica.path, replica.topology}}
    is_event = protocol["task_family"] == "T11"
    if protocol["dataset"] == "ATLAS":
        structure = atlas.build_structure(replica, indices)
        ca = structure.atom_name == "CA"
        xyz = structure.xyz_nm
        if is_event:
            values = [execute(gyration(), structure)]
    else:
        with h5py.File(replica.path, "r") as handle:
            records = data.mdcath_pdb_records(data.md_group(handle))
        ca = np.array([line[12:16].strip() == "CA" for line in records], dtype=bool)
        xyz = data.read_sample(replica, indices).xyz_nm.astype(float)
        if is_event:
            mass, _, _ = data.atom_metadata(replica)
            weights = mass / mass.sum()
            center = np.einsum("tnd,n->td", xyz, weights)
            values = [np.sqrt(np.einsum("tnd,n->t", (xyz - center[:, None, :]) ** 2, weights))]
    n_ca = int(ca.sum())
    if n_ca != replica.n_residues:
        raise ValueError(f"Cα count mismatch for {system}")
    if not is_event:
        xyz = xyz[:, ca]
        values = []
        for fractions in protocol["observable"]["target_pair_fractions"]:
            i, j = [(n_ca - 1) * a // b for a, b in fractions]
            delta = xyz[:, i] - xyz[:, j]
            distance = np.linalg.norm(delta, axis=-1)
            values.append(distance)
    if any(file_identity(name) != stamp for name, stamp in files.items()):
        raise ValueError(f"source changed during read for {system}")
    return values, n_ca, list(files.values())


def task_for(protocol, target, n_ca, temperature_k):
    pred = dict(type="path", horizon_ns=protocol["prediction_ns"], unit="nm")
    if protocol["task_family"] == "T11":
        event = protocol["event"]
        node = {"op": "gyration"}
        pred.update(type="first_passage", threshold=event["training_scale_nm"] * n_ca ** (1 / 3),
                    direction=event["direction"], dwell_ns=event["dwell_frames"] * protocol["stride_ns"])
    else:
        i, j = [(n_ca - 1) * a // b
                for a, b in protocol["observable"]["target_pair_fractions"][target]]
        # The data adapters use contiguous integer residue IDs in C-alpha order.
        left, right = ({"op": "center", "select": {"residues": [k], "name": "CA"}} for k in (i, j))
        node = {"op": "distance", "a": left, "b": right, "quantize": -1}
    return parse_task(dict(id=f"{protocol['id']}/{target}", observable=node, prediction=pred,
        condition={"temperature_K": temperature_k},
        budget={"max_history_ns": protocol["observed_history_ns"]},
        protocol={"stride_ns": protocol["stride_ns"], "observed_history_ns": protocol["observed_history_ns"]}))


def frozen_seed(protocol, seed, target, rep, origin, history):
    if protocol["dataset"] == "ATLAS":
        start = origin - max(protocol["retained_history_frames"]) + 1
        return np.random.SeedSequence([seed, rep, start])
    if protocol["task_family"] == "T01":
        return np.random.SeedSequence([seed, origin, target])
    return np.random.SeedSequence([seed, target, origin, history])


def read_reference(protocol):
    reference = {}
    for row in iter_reference_scores(ROOT, protocol):
        if protocol["tracks"][row["track"]]["status"] != "development":
            continue
        arm = row.get("arm")
        if arm in {"target", "target_only_var", "target_history"}:
            arm = "target_history"
        elif arm is None and row.get("context_id") == row.get("subset") == 0:
            arm = "target_history"
        elif arm != "persistence":
            continue
        key = reference_key(protocol, dict(row, target=row["query"], origin=row["start"], arm=arm))
        if key in reference:
            raise ValueError(f"duplicate archived case: {key}")
        reference[key] = row["score"]
    return reference


def reference_key(protocol, row):
    arm = row["arm"]
    is_atlas = protocol["dataset"] == "ATLAS"
    is_event = protocol["task_family"] == "T11"
    if not is_atlas and is_event and arm == "persistence":
        return None
    seed = row.get("seed") if is_atlas and (not is_event or arm != "persistence") else None
    history = None if is_atlas else row["history"]
    return (row["track"], row["system"], row["replica"], row["target"], row["origin"], arm, seed, history)


def run_protocol(protocol, roots):
    h_grid = protocol["retained_history_frames"]
    is_event = protocol["task_family"] == "T11"
    n_targets = 1 if is_event else len(protocol["observable"]["target_pair_fractions"])
    training, identities, rows, coverage = [], {}, [], []
    times = defaultdict(float)
    for track in protocol["tracks"].values():
        if track["status"] == "training":
            for rec in track["replicas"]:
                tick = perf_counter()
                values, _, files = load_series(protocol, rec, roots)
                times["train_load_projection"] += perf_counter() - tick
                training.append(values)
                identities.update((f["path"], f) for f in files)
    tick = perf_counter()
    models, fit_rows = {}, {}
    for q in range(n_targets):
        for h in h_grid:
            windows = [make_windows(x[q][:, None], h) for x in training]
            step = protocol.get("training_window_step_frames", 1)
            x, y = (np.concatenate([w[k][::step] for w in windows]) for k in (0, 1))
            models[q, h] = TokenDynamics.fit(x, y, ridge=protocol.get("ridge", 1e-4))
            fit_rows[f"{q}:{h}"] = len(x)
    times["fit"] = perf_counter() - tick
    reference = read_reference(protocol)
    matched, generated_keys = [], set()
    for track_id, track in protocol["tracks"].items():
        if track["status"] != "development":
            continue
        for rec in track["replicas"]:
            tick = perf_counter()
            values, n_ca, files = load_series(protocol, rec, roots)
            times["development_load_projection"] += perf_counter() - tick
            identities.update((f["path"], f) for f in files)
            system, rep = rec["system"], rec["replica"]
            for target, series in enumerate(values):
                task = task_for(protocol, target, n_ca, rec["temperature_k"])
                grid = protocol["window_grid"]
                origins = range(grid["first_end_frame"], len(series) - task.horizon_frames,
                                grid["spacing_frames"])
                count = dict(track=track_id, system=system, cluster=rec["cluster"], replica=rep, target=target,
                             candidates=len(origins), eligible=0, events=0, censored=0, task_sha256=task.hash)
                if is_event:
                    count["threshold_nm"] = task.prediction.threshold
                for origin in origins:
                    case = benchmark_case(task, series, origin)
                    if case is None:
                        continue
                    count["eligible"] += 1
                    count["events"] += int(bool(case.label.event))
                    count["censored"] += int(bool(case.label.censored))
                    base = dict(track=track_id, system=system, replica=rep, target=target, origin=origin)
                    for seed in protocol["seeds"]:
                        for history in h_grid:
                            model = models[target, history]
                            noise = frozen_seed(protocol, seed, target, rep, origin, history)
                            invalid = 0

                            def predict(prefix, steps):
                                nonlocal invalid
                                paths = generate(model, prefix[-history:, None], steps,
                                                 protocol["rollout_samples"], noise)[:, :, 0]
                                invalid = int((paths < 0).sum())
                                return paths

                            tick = perf_counter()
                            score = evaluate_case(case, predict, survival=is_event)
                            times["target_history_generation_and_score"] += perf_counter() - tick
                            rows.append(dict(base, arm="target_history", history=history, seed=seed,
                                             score=score, negative_samples=invalid))
                        # The ATLAS event archive stores one deterministic row per window.
                        if protocol["id"] == "atlas-t11-expanded-dev" and seed != protocol["seeds"][0]:
                            continue
                        tick = perf_counter()
                        score = evaluate_case(case, lambda prefix, steps: np.full((1, steps), prefix[-1]),
                                              survival=is_event)
                        times["persistence_generation_and_score"] += perf_counter() - tick
                        rows.append(dict(base, arm="persistence", history=1, seed=seed,
                                         score=score, negative_samples=0))
                coverage.append(count)
    for row in rows:
        key = reference_key(protocol, row)
        if key is not None:
            if key in generated_keys:
                raise ValueError(f"duplicate replay case: {key}")
            matched.append(abs(row["score"] - reference[key]))
            generated_keys.add(key)
    if generated_keys != reference.keys() or not matched or max(matched) > 1e-10:
        raise ValueError(f"archive replay mismatch for {protocol['id']}: "
                         f"{len(generated_keys)}/{len(reference)}, max delta {max(matched, default=None)}")
    return dict(id=protocol["id"], metric=protocol["metric"], prediction_rows=rows, coverage=coverage,
                evidence=dict(compared_rows=len(matched), unique_reference_rows=len(generated_keys),
                              max_abs_difference=max(matched)),
                file_identities=list(identities.values()), training_windows=fit_rows,
                timing_seconds=dict(times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", action="append")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    protocols = {p["id"]: p for p in load_protocols(ROOT)}
    requested = args.protocol or list(protocols)
    roots = tomllib.loads((ROOT / "configs/local.toml").read_text())["paths"]
    source_paths = ("prism/data.py", "prism/v2/benchmark.py", "prism/v2/benchmark_scores.py",
                    "prism/v2/benchmark_protocols.py", "prism/v2/atlas.py", "prism/v2/dynamics.py",
                    "prism/v2/operators.py", "prism/v2/labels.py", "prism/v2/taskspec.py",
                    "scripts/v2_replay_benchmark.py")
    config = dict(protocols={p: protocols[p] for p in requested}, arms=["target_history", "persistence"],
                  data_access=["training", "development"], reference_tolerance=1e-10)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    config_path = args.out.with_suffix(".config.json")
    with config_path.open("x") as stream:
        json.dump(config, stream, allow_nan=False, indent=2)
    result = dict(config_sha256=sha256(config_path.read_bytes()).hexdigest(), code=code_version(),
        source_sha256={p: sha256((ROOT / p).read_bytes()).hexdigest() for p in source_paths},
        protocols=[], failures=[])
    for pid in requested:
        try:
            result["protocols"].append(run_protocol(protocols[pid], roots))
            print(pid, result["protocols"][-1]["evidence"], flush=True)
        except Exception as exc:
            result["failures"].append(dict(protocol=pid, type=type(exc).__name__, message=str(exc)))
            print(pid, type(exc).__name__, str(exc), flush=True)
    with args.out.open("x") as stream:
        json.dump(result, stream, allow_nan=False, separators=(",", ":"))
    if result["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
