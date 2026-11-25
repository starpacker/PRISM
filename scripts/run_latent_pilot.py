"""Run dense latent projections and predictive bottlenecks on common ATLAS windows."""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import subprocess
import time
import tomllib

import numpy as np
import torch

from prism.bottleneck import fit_bottleneck
from prism.data import Replica, atom_metadata
from prism.metrics import path_metrics
from prism.tasks import TaskSpec, observe
from scripts.audit_data import dump
from scripts.run_e0 import load
from scripts.run_gaussian import learning_projections
from scripts.run_nonlinear import fit, generate


def pick_features(res):
    n = res.shape[-2]
    nodes = np.rint(np.linspace(0, n - 1, 12)).astype(int)
    a, b = np.triu_indices(len(nodes), k=1)
    return np.linalg.norm(res[..., nodes[a], :] - res[..., nodes[b], :], axis=-1)


def to_replica(row):
    return Replica(**{key: Path(row[key]) if key in ("path", "topology") else row[key]
                       for key in Replica.__dataclass_fields__})


class NativeProjection:
    def __init__(self, model):
        self.model = model

    def project(self, x):
        _, _, latent, _ = self.model.transform(x.reshape(-1, x.shape[-1]), to_numpy=True)
        return latent.reshape(*x.shape[:-1], -1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--native-spib", action="store_true", help="use the separately installed author SPIB wheel")
    args = parser.parse_args()
    if args.native_spib:
        from scripts.smoke_spib import fit_native
        from spib import __version__
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    cfg = tomllib.loads(Path("configs/m2_latent.toml").read_text())
    pilot = tomllib.loads(Path("configs/m2_atlas.toml").read_text())
    local = tomllib.loads(Path("configs/local.toml").read_text())
    labels = json.loads(Path("results/M0_reference_samples.json").read_text())
    systems = defaultdict(dict)
    for row in map(json.loads, Path("data/manifests/smoke.jsonl").read_text().splitlines()):
        if row["dataset"] == "ATLAS":
            systems[row["system"]][row["replicate"]] = row
    cohort = sorted(systems, key=lambda name: (systems[name][1]["n_residues"], name))[:cfg["systems"]]
    torch.set_num_threads(1)
    steps = max(pilot["horizons_steps"])
    hmax = max(cfg["histories"])
    block = hmax + steps
    stride = local["smoke"]["atlas_stride"]
    starts = np.arange(pilot["starts"]) * block + hmax - 1
    future_ids = starts[:, None] + np.arange(1, steps + 1)[None]
    results = []
    diagnostics = []
    for index, name in enumerate(cohort):
        print(name, flush=True)
        seed = cfg["seed"] + index * 100
        r = {i: to_replica(row) for i, row in systems[name].items()}
        masses, units, _ = atom_metadata(r[1])
        tasks = [TaskSpec(**task) for task in labels[f"ATLAS:{name}"]["tasks"]]
        train_idx = np.arange(pilot["fit_frames_per_replica"]) * stride
        train = [load(r[i], train_idx, masses, units) for i in (1, 2)]
        x = np.stack([pick_features(res) for _, res in train])
        mean = x.mean(axis=(0, 1))
        std = np.maximum(x.std(axis=(0, 1)), 1e-6)
        x = (x - mean) / std
        y = np.stack([np.stack([observe(task, atom, masses, res) for task in tasks], axis=-1)
                      for atom, res in train])
        scale = y.std(axis=(0, 1))
        dimension = cfg["latent_dimension"]
        if args.native_spib:
            bounds = systems[name][1]["fit_select_ranges"][1]
            frames = np.arange(bounds[0], bounds[1]) * stride
            _, val_residue = load(r[1], frames, masses, units)
            val_x = (pick_features(val_residue) - mean) / std
            out_dir = Path("runs/M2_native_spib") / name
            out_dir.mkdir(exist_ok=True, parents=True)
            torch.manual_seed(seed)
            before = time.perf_counter()
            try:
                model = fit_native(x, val_x[None], seed, out_dir / "model", cfg["lag_frames"])
                native = NativeProjection(model)
                models = [("native_spib_latent_adapter", None, native.project(x), native)]
                diagnostics.append(dict(system=name, status="fit", native_version=__version__,
                                        fit_seconds=time.perf_counter() - before,
                                        convergences=model.convergence_history))
            except (ValueError, RuntimeError) as exc:
                diagnostics.append(dict(system=name, status="failed", native_version=__version__,
                                        message=str(exc) or "Native SPIB raised an empty error. See the fit log.",
                                        fit_seconds=time.perf_counter() - before))
                continue
        else:
            learned = learning_projections(x, cfg["lag_frames"])
            models = [(method, None, x @ p[:dimension].T, p[:dimension]) for method, p in learned.items()]
            for j in [None, *range(len(tasks))]:
                method = "local_spib_reconstruction" if j is None else "task_spib_adaptation"
                before = time.perf_counter()
                fitted = fit_bottleneck(x, None if j is None else y[..., j], dimension, cfg,
                                         seed + (0 if j is None else j + 1), refinement=j is None)
                models.append((method, j, fitted.project(x), fitted))
                diagnostics.append(dict(system=name, method=method, task=None if j is None else tasks[j].name,
                                        active_states=fitted.active_states, training_loss=fitted.training_loss,
                                        fit_seconds=time.perf_counter() - before))
        trained = [(method, j, projector, [(h, *fit(z, y, h, pilot["ridge"])) for h in cfg["histories"]])
                   for method, j, z, projector in models]
        raw_test = np.arange(pilot["starts"] * block) * stride
        atoms, residues = load(r[3], raw_test, masses, units)
        raw_x = (pick_features(residues) - mean) / std
        ref = np.stack([observe(t, atoms, masses, residues)[future_ids] for t in tasks], axis=-1)
        for name_method, selected, projector, trained_variants in trained:
            for h, model, readout in trained_variants:
                init_idx = starts[:, None] - np.arange(h - 1, -1, -1)[None]
                t_start = time.perf_counter()
                holdout = raw_x[init_idx]
                z = holdout @ projector.T if isinstance(projector, np.ndarray) else projector.project(holdout)
                generated = generate(model, z, steps, pilot["rollouts"], seed + 45) @ readout[1:] + readout[0]
                runtime = time.perf_counter() - t_start
                for j, t in enumerate(tasks):
                    for horizon in pilot["horizons_steps"]:
                        values = path_metrics(ref[:, :horizon, j], generated[:, :, :horizon, j], scale[j],
                                              [l for l in pilot["acf_lags"] if l < horizon])
                        results.append(dict(system=name, method=name_method, evaluation_task=t.name,
                                            learned_for_task=None if selected is None else tasks[selected].name,
                                            H=h, latent_dim=dimension, horizon_steps=horizon,
                                            start_frame_ids=raw_test[starts].tolist(), rollout_seconds=runtime,
                                            **values))
    output = "results/M2_native_spib.json" if args.native_spib else "results/M2_latent_pilot.json"
    dump(Path(output), {"git_commit": commit, "config": cfg, "pilot_config": pilot,
         "device": "CPU", "torch": str(torch.__version__), "systems": cohort,
         "fit_diagnostics": diagnostics, "results": results})


if __name__ == "__main__":
    main()
