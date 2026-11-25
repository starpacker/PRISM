"""Compare validation-selected streaming memory with exact endpoint baselines."""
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
from prism.memory import ExponentialMemory
from prism.metrics import path_metrics
from prism.projector import MappingSpec
from prism.tasks import TaskSpec
from scripts.audit_data import dump
from scripts.run_latent_pilot import to_replica
from scripts.run_q2_diagnostic import distance, load_centers, geometry_readout


def models_for_paths(train, mass, cfg):
    h = cfg["observed_frames"]
    models = {f"ar_{length}": LinearDynamics.fit([x[h-length:] for x in train], length, cfg["ridge"], mass,
                                                pool_past=(length == h))
              for length in (1, 2, h)}
    models.update({f"ema_{decay}": ExponentialMemory.fit(train, h, decay, cfg["ridge"], mass)
                   for decay in cfg["decays"]})
    return models


def evaluate(task, mapping, models, reference, starts, scale, cfg, seed):
    steps = max(cfg["horizons_steps"])
    past = starts[:, None] - np.arange(cfg["observed_frames"] - 1, -1, -1)
    future = starts[:, None] + np.arange(1, steps + 1)
    observed = mapping.apply(reference[past])
    actual = distance(task, reference)[future]
    results = {}
    for name, model in models.items():
        t = time.perf_counter()
        if isinstance(model, ExponentialMemory):
            paths = [model.generate(x, steps, cfg["rollouts"], seed+i) for i, x in enumerate(observed)]
            cache = model.cached_scalars
        else:
            paths = [generate(model, x[-model.history:], steps, cfg["rollouts"], seed+i)
                     for i, x in enumerate(observed)]
            cache = 3 * mapping.K * model.history
        wall = time.perf_counter() - t
        predicted = geometry_readout(task, np.stack(paths), mapping)
        values = {}
        for h in cfg["horizons_steps"]:
            metrics = path_metrics(actual[:, :h], predicted[:, :, :h], scale,
                                   [l for l in cfg["acf_lags"] if l < h])
            a, w = metrics["acf_rmse"], metrics["w1_normalized"]
            metrics["primary"] = (a + w) / 2 if a is not None and w is not None else None
            values[h] = dict(metrics, runtime_sec_50steps=wall, state_scalars=cache,
                             input_frames=(model.observed_frames if isinstance(model, ExponentialMemory)
                                           else model.history))
        results[name] = values
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/smoke.jsonl"))
    parser.add_argument("--tasks", type=Path, default=Path("results/M0_reference_samples.json"))
    parser.add_argument("--out", type=Path, default=Path("results/Q2_streaming_diagnosis.json"))
    args = parser.parse_args()
    cfg = tomllib.loads(Path("configs/q2_streaming.toml").read_text())
    local = tomllib.loads(Path("configs/local.toml").read_text())
    src = args.manifest
    grouped = defaultdict(dict)
    for row in map(json.loads, src.read_text().splitlines()):
        if row["dataset"] == "ATLAS":
            grouped[row["system"]][row["replicate"]] = row
    labels = json.loads(args.tasks.read_text())
    stride = local["smoke"]["atlas_stride"]
    h = cfg["observed_frames"]
    block = h + max(cfg["horizons_steps"])
    val_anchors = np.arange(cfg["validation_starts"]) * block + h - 1
    test_anchors = np.arange(cfg["diagnostic_starts"]) * block + h - 1
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    results = []
    for index, (system, rows) in enumerate(sorted(grouped.items())):
        print(system, flush=True)
        seed = cfg["seed"] + index * 100
        replica = {i: to_replica(row) for i, row in rows.items()}
        masses, units, _ = atom_metadata(replica[1])
        w = np.bincount(units, weights=masses)
        fit, val = rows[1]["fit_select_ranges"]
        nfit = cfg["fit_frames_per_replica"]
        last = val[0] + cfg["validation_starts"] * block
        if nfit > fit[1] or last > val[1]:
            raise ValueError(f"{system} comparison uses unregistered fit or validation frames")
        train = [load_centers(replica[i], np.arange(nfit)*stride, masses, units) for i in (1, 2)]
        validation = load_centers(replica[1], np.arange(val[0], last)*stride, masses, units)
        tasks = [TaskSpec(**t) for t in labels[f"ATLAS:{system}"]["tasks"] if t["operator"] == "pair_distance"]
        pending = []
        for q in tasks:
            scale = float(np.std(np.concatenate([distance(q, p) for p in train])))
            for k in cfg["beads"]:
                mapping = MappingSpec.with_singletons(w, k, q.pairs[0])
                models = models_for_paths([mapping.apply(x) for x in train], mapping.masses, cfg)
                val_scores = evaluate(q, mapping, models, validation, val_anchors, scale, cfg, seed)
                choices = {}
                for horizon in cfg["horizons_steps"]:
                    valid = [(measures[horizon]["primary"], arm) for arm, measures in val_scores.items()
                             if arm.startswith("ema") and measures[horizon]["primary"] is not None]
                    choices[horizon] = min(valid)[1] if valid else None
                pending.append((q, mapping, scale, models, choices, val_scores))
        test = load_centers(replica[3], np.arange(cfg["diagnostic_starts"]*block)*stride, masses, units)
        for q, mapping, scale, models, choices, val_scores in pending:
            selected = {arm: model for arm, model in models.items() if arm in choices.values() or arm.startswith("ar")}
            scores = evaluate(q, mapping, selected, test, test_anchors, scale, cfg, seed + 200_000)
            for horizon in cfg["horizons_steps"]:
                results.append(dict(system=system, task=q.name, K=mapping.K,
                                    horizon_steps=horizon, mapping_hash=mapping.mapping_hash,
                                    chosen_ema=choices[horizon], test_seed=seed+200_000,
                                    validation={arm: m[horizon] for arm, m in val_scores.items()},
                                    diagnosis_R3={arm: m[horizon] for arm, m in scores.items()}))
    dump(args.out, dict(
        config=cfg, git_commit=commit, manifest_sha256=sha256(src.read_bytes()).hexdigest(),
        protocol="R1/R2 fit, purged R1 decay choice, independent R3",
        tasks_sha256=sha256(args.tasks.read_bytes()).hexdigest(),
        contemporaneous_state_only=True, results=results))


if __name__ == "__main__":
    main()
