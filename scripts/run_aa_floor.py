"""Estimate within-protein replica disagreement from paired 5 ns reference windows."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tomllib

import numpy as np
from scipy.stats import wasserstein_distance

from prism.data import atom_metadata
from prism.metrics import acf
from prism.tasks import TaskSpec, observe
from scripts.audit_data import dump
from scripts.run_e0 import load
from scripts.run_latent_pilot import to_replica


def main():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    local = tomllib.loads(Path("configs/local.toml").read_text())
    cfg = tomllib.loads(Path("configs/m2_atlas.toml").read_text())
    manifest = Path("data/manifests/smoke.jsonl")
    rows = defaultdict(dict)
    for row in map(json.loads, manifest.read_text().splitlines()):
        if row["dataset"] == "ATLAS":
            rows[row["system"]][row["replicate"]] = row
    start_frame = 450
    stride = local["smoke"]["atlas_stride"]
    steps = max(cfg["horizons_steps"])
    frames = np.arange(start_frame, start_frame + cfg["starts"] * steps) * stride
    tasks = json.loads(Path("results/M0_reference_samples.json").read_text())
    results = []
    for system, ensemble in sorted(rows.items()):
        print(system, flush=True)
        sample = [to_replica(ensemble[i]) for i in (2, 3)]
        masses, units, _ = atom_metadata(sample[0])
        traces = [load(r, frames, masses, units) for r in sample]
        for task_data in tasks[f"ATLAS:{system}"]["tasks"]:
            task = TaskSpec(**task_data)
            paths = [observe(task, xyz, masses, centers).reshape(cfg["starts"], steps)
                     for xyz, centers in traces]
            a, b = [acf(y, cfg["acf_lags"]) for y in paths]
            results.append(dict(
                system=system, task=task.name, operator=task.operator,
                reference_w1_raw=float(wasserstein_distance(paths[0].ravel(), paths[1].ravel())),
                reference_acf_rmse=None if a is None or b is None else float(np.sqrt(np.mean((a-b)**2))),
                replicas={str(i): y.tolist() for i, y in zip([2, 3], paths, strict=True)},
            ))
    dump(Path("results/M2_reference_replica_floor.json"), {
        "protocol": "ATLAS reference windows at the same times in replicas R2 and R3",
        "git_commit": commit, "manifest_sha256": sha256(manifest.read_bytes()).hexdigest(),
        "stride_raw_frames": stride, "raw_frame_indices": frames.tolist(), "acf_lags": cfg["acf_lags"],
        "n_windows": cfg["starts"], "steps": steps, "rows": results,
    })


if __name__ == "__main__":
    main()
