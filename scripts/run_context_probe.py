"""Probe conditional information beyond query endpoints on fresh ATLAS development proteins."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tomllib

import numpy as np

from prism.context import partial_scores
from prism.context_gate import ResidualForecast, choose_context, proposed_residues
from prism.data import atom_metadata, inspect_atlas
from prism.geometry import residue_centers
from prism.splits import purged_ranges
from scripts.audit_data import dump, static_xyz
from scripts.run_q2_diagnostic import load_centers


def trajectories(centers, pair, history, horizon):
    a, b = pair
    y = np.linalg.norm(centers[:, a] - centers[:, b], axis=-1)
    ids = np.arange(history - 1, len(y) - horizon)
    z = centers[ids]
    distances = np.stack([np.linalg.norm(z - z[:, i:i+1], axis=-1) for i in pair], axis=2)
    return y[ids[:, None] - np.arange(history-1, -1, -1)], distances, y[ids+horizon]


def combine(paths, pair, history, horizon):
    return tuple(np.concatenate(parts) for parts in zip(*(trajectories(x, pair, history, horizon) for x in paths),
                                                        strict=True))


def heldout_loss(x, y, z, future, ridge):
    mean, target_mean = x.mean(axis=0), y.mean()
    sd = np.maximum(x.std(axis=0), 1e-6)
    scale = max(float(y.std()), 1e-6)
    x = (x - mean) / sd
    prediction = ((z - mean) / sd) @ np.linalg.solve(
        x.T @ x / len(y) + ridge * np.eye(x.shape[1]), x.T @ (y - target_mean) / len(y))
    return float(np.mean(((future - target_mean - prediction) / scale)**2))


def scores_for_task(train, val, static, pair, horizon, config):
    h = config["history"]
    size = config["selected_residues"]
    x, f, y = combine(train, pair, h, horizon)
    z, g, future = trajectories(val, pair, h, horizon)
    eligible = np.setdiff1d(np.arange(len(static)), pair)
    residual = partial_scores(x, f.reshape(len(x), -1), y).reshape(-1, 2).max(axis=1)
    spatial = np.linalg.norm(static[:, None] - static[list(pair)], axis=-1).min(axis=1)
    learned = eligible[np.argsort(-residual[eligible], kind="stable")[:size]]
    local = eligible[np.argsort(spatial[eligible], kind="stable")[:size]]
    remote = eligible[np.argsort(-spatial[eligible], kind="stable")[:size]]
    rows = []
    for arm, values, valid, selected in (
        ("anchor_only", x[:, -1:], z[:, -1:], []),
        ("pooled_distance_history", np.c_[x[:, :-1].mean(axis=1), x[:, -1]],
         np.c_[z[:, :-1].mean(axis=1), z[:, -1]], []),
        ("ordered_distance_history", x, z, []),
        *( (name, np.c_[x, f[:, indices].reshape(len(x), -1)],
             np.c_[z, g[:, indices].reshape(len(z), -1)], indices.tolist())
           for name, indices in (("static_near", local), ("static_far", remote),
                                 ("learned_residual", learned), ("full_residue_geometry", eligible)) ),
    ):
        rows.append(dict(arm=arm, input_dimensions=values.shape[1], residues=selected,
                         normalized_mse=heldout_loss(values, y, valid, future, config["ridge"]),
                         validation_targets=len(future)))
    return rows


def gated_comparison(train, val, static, pair, horizon, config, gate):
    h = config["history"]
    per_replica = [trajectories(x, pair, h, horizon) for x in train]
    fit = tuple(np.concatenate(parts) for parts in zip(*per_replica, strict=True))
    x, f, y = fit
    z, features, future = trajectories(val, pair, h, horizon)
    eligible = np.setdiff1d(np.arange(len(static)), pair)
    distances = np.linalg.norm(static[:, None] - static[list(pair)], axis=-1).min(axis=1)
    k, ridge = gate["selected_residues"], gate["ridge"]
    (name, strength), core, candidates = choose_context(
        per_replica, eligible, distances, k, gate["strengths"], ridge, gate["minimum_relative_gain"])
    kept = proposed_residues(fit, eligible, distances, k, name) if strength else np.array([], dtype=int)
    scale = max(float(y.std()), 1e-6)
    if strength:
        model = ResidualForecast.fit(x, f, y, kept, strength, ridge)
        prediction = model.predict(z, features)
        error = float(np.mean(((future - prediction) / scale)**2))
    else:
        error = heldout_loss(x, y, z, future, ridge)
    return dict(arm="gated_context", proposal=name, strength=strength, residues=kept.tolist(),
                input_dimensions=h + 2*len(kept), normalized_mse=error, validation_targets=len(future),
                inner_core_mse=core, inner_candidates={f"{name}_{s}": value for (name, s), value in candidates.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gated", action="store_true")
    args = parser.parse_args()
    gate = tomllib.loads(Path("configs/q2_context_gate.toml").read_text()) if args.gated else None
    cfg = tomllib.loads(Path("configs/q2_context_probe.toml").read_text())
    local = tomllib.loads(Path("configs/local.toml").read_text())
    cohort_path = Path("data/splits/atlas_phase2_cohort.json")
    tasks_path = Path("data/splits/atlas_phase2_tasks.json")
    cohort = json.loads(cohort_path.read_text())["cohort"]
    tasks = json.loads(tasks_path.read_text())["systems"]
    root = Path(local["paths"]["atlas"])
    stride = local["smoke"]["atlas_stride"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    data = dict(protocol="Fresh development fold only. R1/R2 fit; purged R1 suffix scores",
                config=cfg, code_commit=commit, cohort_sha256=sha256(cohort_path.read_bytes()).hexdigest(),
                task_sha256=sha256(tasks_path.read_bytes()).hexdigest(), systems=[])
    data["gate"] = gate
    out = Path("results/Q2_context_gate_development.json" if gate else "results/Q2_context_probe_development.json")
    if cfg["partitions_selector"] != ["train"]:
        raise ValueError("this diagnostic only accepts the development fold")
    for item in cohort:
        if item["split"] != "train":
            continue
        system = item["system"]
        pdb = root / system / f"{system}.pdb"
        if sha256(pdb.read_bytes()).hexdigest() != tasks[system]["reference_sha256"]:
            raise ValueError(f"reference changed since registration: {system}")
        r1, r2 = (inspect_atlas(pdb, rep) for rep in (1, 2))
        masses, units, _ = atom_metadata(r1)
        static = residue_centers(static_xyz(r1), masses, units)
        fit, val = purged_ranges((r1.n_frames - 1) // stride + 1,
                                 cfg["max_protocol_history"], cfg["max_protocol_horizon"])
        f_stop = cfg["fit_frames_per_replica"]
        if not fit[0] == 0 or f_stop > fit[1]:
            raise ValueError(f"fit prefix exceeds the registered window: {system}")
        prefix = np.arange(f_stop) * stride
        training = [load_centers(rep, prefix, masses, units) for rep in (r1, r2)]
        heldout = load_centers(r1, np.arange(*val) * stride, masses, units)
        rows = []
        for task in tasks[system]["tasks"]:
            if task["operator"] != "pair_distance":
                continue
            pair, = task["pairs"]
            for horizon in cfg["horizons_steps"]:
                scores = scores_for_task(training, heldout, static, pair, horizon, cfg)
                if gate:
                    scores.append(gated_comparison(training, heldout, static, pair, horizon, cfg, gate))
                rows.extend(dict(task=task["name"], pair=pair, horizon_steps=horizon, **row) for row in scores)
        print(system, len(rows), flush=True)
        data["systems"].append(dict(system=system, rows=rows, native_stride=stride, dt_ns=r1.dt_ns * stride,
                                    fit_subsampled_bounds=[0, f_stop], evaluation_bounds=list(val),
                                    fit_replicas=[1, 2], evaluation_replica=1))
        temp = out.with_suffix(".tmp")
        dump(temp, data)
        temp.replace(out)


if __name__ == "__main__":
    main()
