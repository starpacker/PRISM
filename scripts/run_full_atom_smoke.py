"""Measured all-supplied-atom and residue-resolution stochastic references."""
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import time
import tomllib

import numpy as np

from prism.data import atom_metadata
from prism.dynamics import generate
from prism.geometry import residue_centers
from prism.metrics import path_metrics
from prism.shared import CoarseGraph, SharedTransition, TransitionFit
from prism.tasks import TaskSpec, observe
from scripts.audit_data import dump, static_xyz
from scripts.run_e0 import load
from scripts.run_latent_pilot import to_replica


def main():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    cfg = tomllib.loads(Path("configs/m2_atlas.toml").read_text())
    local = tomllib.loads(Path("configs/local.toml").read_text())
    stride = local["smoke"]["atlas_stride"]
    manifest = Path("data/manifests/smoke.jsonl")
    by_system = defaultdict(dict)
    for row in map(json.loads, manifest.read_text().splitlines()):
        if row["dataset"] == "ATLAS":
            by_system[row["system"]][row["replicate"]] = row
    names = sorted(by_system, key=lambda n: (by_system[n][1]["n_residues"], n))[:2]
    task_data = json.loads(Path("results/M0_reference_samples.json").read_text())
    horizon, history = max(cfg["horizons_steps"]), 1
    block = horizon + max(cfg["histories"])
    starts = np.arange(cfg["starts"]) * block + max(cfg["histories"]) - 1
    future = starts[:, None] + np.arange(1, horizon + 1)[None]
    records = []
    for name in names:
        print(name, flush=True)
        rep = {i: to_replica(row) for i, row in by_system[name].items()}
        atom_masses, res_idx, _ = atom_metadata(rep[1])
        masses = np.bincount(res_idx, weights=atom_masses)
        tasks = [TaskSpec(**data) for data in task_data[f"ATLAS:{name}"]["tasks"]]
        fixed_atoms = static_xyz(rep[1])
        fixed_residue = residue_centers(fixed_atoms, atom_masses, res_idx)
        fit_idx = np.arange(cfg["fit_frames_per_replica"]) * stride
        training = [load(rep[i], fit_idx, atom_masses, res_idx) for i in [1, 2]]
        dt_ns = rep[1].dt_ns * stride
        fitted = []
        for resolution, ref_xyz, weights, index in (("all_supplied_atoms", fixed_atoms, atom_masses, 0),
                                                    ("full_residue", fixed_residue, masses, 1)):
            graph = CoarseGraph.build(ref_xyz, weights)
            seed_fit = TransitionFit()
            before = time.perf_counter()
            for path in training:
                seed_fit.add(path[index], graph, history, dt_ns)
            coefficients, noise = seed_fit.finalize(cfg["ridge"])
            model = SharedTransition(graph, history, dt_ns, coefficients, noise)
            fitted.append((resolution, index, model, time.perf_counter() - before))
        test = load(rep[3], np.arange(cfg["starts"] * block) * stride, atom_masses, res_idx)
        for resolution, index, model, fit_seconds in fitted:
            before = time.perf_counter()
            generated = np.stack([generate(model, test[index][i:i + 1], horizon,
                                           cfg["rollouts"], cfg["seed"] + j)
                                  for j, i in enumerate(starts)])
            rollout_seconds = time.perf_counter() - before
            generated_residues = generated if index == 1 else residue_centers(generated, atom_masses, res_idx)
            for task in tasks:
                ref = observe(task, test[0], atom_masses, test[1])[future]
                tr = np.concatenate([observe(task, a, atom_masses, r) for a, r in training])
                predicted = observe(task, generated, model.graph.masses, generated_residues)
                metrics = path_metrics(ref, predicted, float(tr.std()), cfg["acf_lags"])
                records.append(dict(system=name, resolution=resolution, physical_nodes=len(model.graph.masses),
                                    task=task.name, dt_ns=dt_ns, H=history, steps=horizon,
                                    fit_seconds=fit_seconds, rollout_seconds=rollout_seconds, **metrics))
    dump(Path("results/M2_full_atom_smoke.json"), {"git_commit": commit, "config": cfg, "rows": records,
                                                 "device": "CPU", "cohort": names})


if __name__ == "__main__":
    main()
