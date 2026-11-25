"""Evaluate an observable-only rival that propagates positive pair distance."""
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
from prism.gyration import MomentDynamics
from prism.metrics import path_metrics
from prism.tasks import TaskSpec
from scripts.audit_data import dump
from scripts.run_latent_pilot import to_replica
from scripts.run_q2_diagnostic import distance, load_centers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = tomllib.loads(Path("configs/q2_streaming.toml").read_text())
    stride = tomllib.loads(Path("configs/local.toml").read_text())["smoke"]["atlas_stride"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    cohorts = defaultdict(dict)
    for row in map(json.loads, args.manifest.read_text().splitlines()):
        if row["dataset"] == "ATLAS":
            cohorts[row["system"]][row["replicate"]] = row
    labels = json.loads(args.tasks.read_text())
    out = []
    hmax, steps = config["observed_frames"], max(config["horizons_steps"])
    block = hmax + steps
    anchors = np.arange(config["diagnostic_starts"]) * block + hmax - 1
    lookahead = anchors[:, None] + np.arange(1, steps + 1)
    for i, (system, rows) in enumerate(sorted(cohorts.items())):
        print(system, flush=True)
        replicas = {j: to_replica(row) for j, row in rows.items()}
        mass, units, _ = atom_metadata(replicas[1])
        nfit = config["fit_frames_per_replica"]
        if nfit > rows[1]["fit_select_ranges"][0][1]:
            raise ValueError(f"scalar reference fit exceeds registered prefix: {system}")
        train = [load_centers(replicas[j], np.arange(nfit)*stride, mass, units) for j in (1, 2)]
        tasks = [TaskSpec(**t) for t in labels[f"ATLAS:{system}"]["tasks"] if t["operator"] == "pair_distance"]
        fitted = {}
        for q in tasks:
            target = [distance(q, r) for r in train]
            scale = float(np.std(np.concatenate(target)))
            models = {h: MomentDynamics.fit([(np.zeros_like(y), y) for y in target], h, config["ridge"])
                      for h in (1, 2, hmax)}
            fitted[q.name] = (scale, models)
        frames = np.arange(config["diagnostic_starts"] * block) * stride
        test = load_centers(replicas[3], frames, mass, units)
        seed = config["seed"] + i * 100 + 200_000
        for q in tasks:
            y = distance(q, test)
            scale, models = fitted[q.name]
            for history, model in models.items():
                initial = y[anchors[:, None] - np.arange(history - 1, -1, -1)]
                exogenous = np.zeros((config["rollouts"], steps))
                start = time.perf_counter()
                predicted = np.stack([model.generate(x, exogenous, seed+j) for j, x in enumerate(initial)])
                elapsed = time.perf_counter() - start
                for h in config["horizons_steps"]:
                    score = path_metrics(y[lookahead[:, :h]], predicted[:, :, :h], scale,
                                         [lag for lag in config["acf_lags"] if lag < h])
                    a, w = score["acf_rmse"], score["w1_normalized"]
                    out.append(dict(system=system, task=q.name, H=history, horizon_steps=h,
                                    initialization_frames=history, cached_scalars=history,
                                    rollout_seconds_50_steps=elapsed, seed=seed,
                                    primary=(a+w)/2 if a is not None and w is not None else None, **score))
    dump(args.out, dict(rows=out, git_commit=commit, config=config,
                       manifest_sha256=sha256(args.manifest.read_bytes()).hexdigest(),
                       task_sha256=sha256(args.tasks.read_bytes()).hexdigest(),
                       scope="Observable-only path baseline, no coordinate trajectories generated"))


if __name__ == "__main__":
    main()
