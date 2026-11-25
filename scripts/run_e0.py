"""Fixed mapping observed-history smoke test from independent ATLAS replicas."""
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import time
import tomllib

import numpy as np

from prism.data import Replica, atom_metadata, read_sample
from prism.dynamics import LinearDynamics, generate
from prism.geometry import residue_centers
from prism.metrics import path_metrics
from prism.projector import MappingSpec
from prism.tasks import TaskSpec, observe
from scripts.audit_data import dump


def load(r, idx, masses, units):
    xyz = read_sample(r, idx).xyz_nm
    xyz = xyz - np.average(xyz, axis=-2, weights=masses)[:, None, :]
    return xyz, residue_centers(xyz, masses, units)


def geometry_readout(task, path, mapping):
    memberships = np.empty(len(mapping.source_masses), dtype=int)
    for bead, members in enumerate(mapping.membership):
        memberships[list(members)] = bead
    return observe(task, path, mapping.masses, path[..., memberships, :])


def main():
    config = tomllib.loads(Path("configs/local.toml").read_text())
    cfg = config["e0"]
    stride = config["smoke"]["atlas_stride"]
    seed = config["smoke"]["seed"]
    manifest = Path("data/manifests/smoke.jsonl")
    by_system = {}
    for row in map(json.loads, manifest.read_text().splitlines()):
        if row["dataset"] == "ATLAS":
            by_system.setdefault(row["system"], {})[row["replicate"]] = row
    systems = sorted(by_system, key=lambda p: (by_system[p][1]["n_residues"], p))[:cfg["atlas_systems"]]
    labels = json.loads(Path("results/M0_reference_samples.json").read_text())
    rows, traces = [], {}
    for system in systems:
        print(system, flush=True)
        replicas = {}
        for index, row in by_system[system].items():
            fields = {k: row[k] for k in Replica.__dataclass_fields__}
            fields.update(path=Path(fields["path"]), topology=Path(fields["topology"]))
            replicas[index] = Replica(**fields)
        masses, units, _ = atom_metadata(replicas[1])
        mapping = MappingSpec.uniform(np.bincount(units, weights=masses), cfg["beads"])
        train_idx = np.arange(cfg["fit_frames_per_replica"]) * stride
        test_idx = np.arange(cfg["starts"] * (cfg["steps"] + cfg["history"])) * stride
        fit_range = by_system[system][1]["fit_select_ranges"][0]
        if len(train_idx) > fit_range[1]:
            raise ValueError(f"fit start list crosses the registered boundary: {system}")
        train = [load(replicas[i], train_idx, masses, units) for i in (1, 2)]
        tasks = [TaskSpec(**task) for task in labels[f"ATLAS:{system}"]["tasks"]]
        projected_train = [mapping.apply(z) for _, z in train]
        started = time.perf_counter()
        model = LinearDynamics.fit(projected_train, cfg["history"], cfg["ridge"], mapping.masses)
        train_seconds = time.perf_counter() - started
        test_atom, test_residue = load(replicas[3], test_idx, masses, units)
        block = cfg["steps"] + cfg["history"]
        starts = list(range(0, len(test_idx), block))
        init = [mapping.apply(test_residue[i:i + cfg["history"]]) for i in starts]
        started = time.perf_counter()
        generated = np.stack([generate(model, history, cfg["steps"], cfg["rollouts"], seed + index)
                              for index, history in enumerate(init)])
        dynamics_rollout_seconds = time.perf_counter() - started
        fixed = np.broadcast_to(np.stack(init)[:, -1, None, None], generated.shape)
        trace = traces[system] = {"mapping": asdict(mapping), "mapping_hash": mapping.mapping_hash,
                                  "training_replicas": [1, 2], "training_frame_indices": train_idx.tolist(),
                                  "test_replicate": 3,
                                  "initial_frame_indices": [test_idx[i:i + cfg["history"]].tolist() for i in starts],
                                  "evaluation_frame_indices": [
                                      test_idx[i + cfg["history"]:i + block].tolist() for i in starts],
                                  "dt_ns": stride * replicas[3].dt_ns, "tasks": {}}
        for task in tasks:
            y_train = np.concatenate([observe(task, x, masses, z) for x, z in train])
            z_train = np.concatenate([geometry_readout(task, z, mapping) for z in projected_train])
            design = np.column_stack((np.ones(len(z_train)), z_train))
            intercept, slope = np.linalg.lstsq(design, y_train, rcond=1e-10)[0]
            reference = observe(task, test_atom, masses, test_residue)
            reference = np.stack([reference[i + cfg["history"]:i + block] for i in starts])
            train_scale = float(y_train.std())
            oracle = intercept + slope * geometry_readout(task, mapping.apply(test_residue), mapping)
            oracle = np.stack([oracle[i + cfg["history"]:i + block] for i in starts])
            outputs = {"reference": reference.tolist(), "oracle_input": oracle.tolist()}
            for method, paths in (("fixed_cg_linear", generated), ("persistence", fixed)):
                y = intercept + slope * geometry_readout(task, paths, mapping)
                outputs[method] = np.where(np.isfinite(y), y, None).tolist()
                records = path_metrics(reference, y, train_scale, cfg["acf_lags"])
                rows.append(dict(system=system, task=task.name, operator=task.operator, method=method,
                                 train_scale=train_scale, oracle_input_mae=float(np.mean(abs(reference - oracle))),
                                 K=mapping.K, H=cfg["history"], mapping_hash=mapping.mapping_hash,
                                 history_ns=(cfg["history"] - 1) * trace["dt_ns"],
                                 dt_ns=trace["dt_ns"], horizon_ns=cfg["steps"] * trace["dt_ns"],
                                 n_starts=cfg["starts"], n_rollouts=cfg["rollouts"], seed=seed,
                                 protocol="observed_history_within_protein",
                                 train_seconds=train_seconds if method == "fixed_cg_linear" else None,
                                 dynamics_rollout_seconds=dynamics_rollout_seconds if method == "fixed_cg_linear" else None,
                                 **records))
            trace["tasks"][task.name] = outputs
    dump(Path("results/M0_e0.json"), {
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "config": config, "manifest_sha256": sha256(manifest.read_bytes()).hexdigest(),
        "versions": {p: version(p) for p in ("numpy", "scipy", "mdtraj", "h5py")},
        "device": "CPU", "precision": "float64", "metrics": rows, "traces": traces,
    })


if __name__ == "__main__":
    main()
