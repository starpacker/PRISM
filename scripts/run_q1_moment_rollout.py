"""Test an extra physical mass moment with matched generated centroid paths."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import tomllib

import numpy as np

from prism.data import atom_metadata
from prism.dynamics import LinearDynamics, generate
from prism.geometry import radius_of_gyration
from prism.gyration import MomentDynamics, gyration_decomposition
from prism.metrics import path_metrics
from prism.projector import MappingSpec
from scripts.audit_data import dump
from scripts.run_e0 import load
from scripts.run_latent_pilot import to_replica


def run_system(system, rows, cfg, stride, seed):
    rep = {i: to_replica(r) for i, r in rows.items()}
    mass, units, _ = atom_metadata(rep[1])
    mass_per_residue = np.bincount(units, weights=mass)
    train_idx = np.arange(cfg["fit_frames_per_replica"]) * stride
    train = [load(rep[i], train_idx, mass, units) for i in (1, 2)]
    train_reference = np.concatenate([radius_of_gyration(atom, mass) for atom, _ in train])
    scale = float(train_reference.std())
    models = []
    for k in cfg["beads"]:
        mapping = MappingSpec.uniform(mass_per_residue, k)
        components = [gyration_decomposition(atom, mass, units, mapping, res) for atom, res in train]
        ztrain = [mapping.apply(res) for _, res in train]
        mean_moment = float(np.concatenate([s for _, s in components]).mean())
        baseline = np.sqrt(np.concatenate([b for b, _ in components]))
        coefficients = np.linalg.lstsq(np.column_stack((np.ones(len(baseline)), baseline)),
                                       train_reference, rcond=1e-10)[0]
        for h in cfg["histories"]:
            model = LinearDynamics.fit(ztrain, h, cfg["ridge"], mapping.masses)
            moment = MomentDynamics.fit(components, h)
            models.append((k, h, mapping, model, moment, mean_moment, coefficients))

    hmax, steps = max(cfg["histories"]), max(cfg["horizons_steps"])
    block = hmax + steps
    frames = np.arange(cfg["diagnostic_starts"] * block) * stride
    test_xyz, test_residue = load(rep[3], frames, mass, units)
    starts = np.arange(cfg["diagnostic_starts"]) * block + hmax - 1
    future = starts[:, None] + np.arange(1, steps + 1)
    y = radius_of_gyration(test_xyz, mass)[future]
    output = []
    for k, h, mapping, model, moment, mean_moment, coefficients in models:
        test_b, test_m = gyration_decomposition(test_xyz, mass, units, mapping, test_residue)
        init_index = starts[:, None] - np.arange(h - 1, -1, -1)
        init_coarse = mapping.apply(test_residue[init_index])
        begin = time.perf_counter()
        coarse = np.stack([generate(model, x, steps, cfg["rollouts"], seed + i)
                           for i, x in enumerate(init_coarse)])
        coarse_wall = time.perf_counter() - begin
        coarse_gyration = radius_of_gyration(coarse, mapping.masses)
        between = coarse_gyration**2
        begin = time.perf_counter()
        internal = np.stack([moment.generate(past, f, seed + 90_000 + i)
                             for i, (past, f) in enumerate(zip(test_m[init_index], between, strict=True))])
        moment_wall = time.perf_counter() - begin
        modes = {"affine_centroids": (coefficients[0] + coefficients[1] * coarse_gyration, 0),
                 "constant_moment": (np.sqrt(between + mean_moment), 0),
                 "dynamic_moment": (np.sqrt(between + internal), 1)}
        for name, (predicted, extra) in modes.items():
            for horizon in cfg["horizons_steps"]:
                metrics = path_metrics(y[:, :horizon], predicted[:, :, :horizon], scale,
                                       [t for t in cfg["acf_lags"] if t < horizon])
                a, w = metrics["acf_rmse"], metrics["w1_normalized"]
                metrics["primary"] = None if a is None or w is None else (a + w) / 2
                output.append(dict(system=system, K=k, H=h, horizon_steps=horizon, arm=name,
                                   state_scalars=(3*k+extra)*h, dt_ns=stride*rep[3].dt_ns,
                                   mapping_hash=mapping.mapping_hash, seed=seed,
                                   initialization_frame_indices=frames[init_index].tolist(),
                                   geometry_rollout_seconds=coarse_wall, moment_rollout_seconds=moment_wall if extra else 0.,
                                   **metrics))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/smoke.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("results/Q1_moment_rollout_diagnosis.json"))
    args = parser.parse_args()
    cfg = tomllib.loads(Path("configs/q2_diagnostic.toml").read_text())
    local = tomllib.loads(Path("configs/local.toml").read_text())
    src = args.manifest
    roots = defaultdict(dict)
    for row in map(json.loads, src.read_text().splitlines()):
        if row["dataset"] == "ATLAS":
            roots[row["system"]][row["replicate"]] = row
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    result = []
    for i, (system, rows) in enumerate(sorted(roots.items())):
        print(system, flush=True)
        result.extend(run_system(system, rows, cfg, local["smoke"]["atlas_stride"], cfg["seed"] + 100*i))
    dump(args.out, dict(
        git_commit=commit, config=cfg, manifest_sha256=sha256(src.read_bytes()).hexdigest(),
        protocol="Paired R3 diagnostic. The dynamic moment rollout only sees generated coarse geometry and initialized past moment.",
        rows=result))


if __name__ == "__main__":
    main()
