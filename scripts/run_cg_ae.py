"""Coordinate reconstruction mapping in the same legal CG candidate bank."""
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import tomllib

import numpy as np

from prism.data import atom_metadata
from prism.tasks import TaskSpec
from scripts.audit_data import dump
from scripts.run_atlas_pilot import candidates, fit_trial, load, score
from scripts.run_latent_pilot import to_replica


def reconstruction_risk(mapping, train, validation):
    x = np.concatenate([mapping.apply(z) for _, z in train])
    y = np.concatenate([z for _, z in train])
    x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
    matrix = (x - x_mean).transpose(0, 2, 1).reshape(-1, mapping.K)
    target = (y - y_mean).transpose(0, 2, 1).reshape(len(matrix), -1)
    decoder = np.linalg.lstsq(matrix, target, rcond=1e-7)[0]
    z = mapping.apply(validation)
    reconstruction = np.einsum("fkd,kr->frd", z - x_mean, decoder) + y_mean
    return float(((validation - reconstruction)**2).mean())


def main():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    cfg = tomllib.loads(Path("configs/m2_atlas.toml").read_text())
    local = tomllib.loads(Path("configs/local.toml").read_text())
    stride = local["smoke"]["atlas_stride"]
    rows = defaultdict(dict)
    for row in map(json.loads, Path("data/manifests/smoke.jsonl").read_text().splitlines()):
        if row["dataset"] == "ATLAS":
            rows[row["system"]][row["replicate"]] = row
    labels = json.loads(Path("results/M0_reference_samples.json").read_text())
    all_sorted = sorted(rows)
    chosen = sorted(all_sorted, key=lambda s: (rows[s][1]["n_residues"], s))[:4]
    results = []
    cfg_length = max(cfg["histories"]) + max(cfg["horizons_steps"])
    for name in chosen:
        print(name, flush=True)
        replicas = {i: to_replica(row) for i, row in rows[name].items()}
        masses, units, _ = atom_metadata(replicas[1])
        res_mass = np.bincount(units, weights=masses)
        tasks = [TaskSpec(**t) for t in labels[f"ATLAS:{name}"]["tasks"]]
        frames = np.arange(cfg["fit_frames_per_replica"]) * stride
        trained = [load(replicas[i], frames, masses, units) for i in (1, 2)]
        a, b = rows[name][1]["fit_select_ranges"][1]
        val = load(replicas[1], np.arange(a, b) * stride, masses, units)[1]
        trainers = []
        index = all_sorted.index(name)
        for k in cfg["beads"]:
            banks = list(candidates(res_mass, k, tasks, cfg["candidate_seed"] + index))
            errors = [(reconstruction_risk(mapping, trained, val), mapping) for _, mapping in banks]
            minimum, mapping = min(errors, key=lambda row: (row[0], row[1].mapping_hash))
            for h in cfg["histories"]:
                model, readout = fit_trial(mapping, h, trained, masses, tasks, cfg["ridge"])
                trainers.append((k, h, mapping, minimum, model, readout))
        heldout = load(replicas[3], np.arange(cfg["starts"] * cfg_length) * stride, masses, units)
        starts = np.arange(cfg["starts"]) * cfg_length + max(cfg["histories"]) - 1
        for k, h, mapping, error, model, readout in trainers:
            scores, _, elapsed = score(model, mapping, readout, tasks, heldout, masses, h, cfg,
                                       starts.tolist(), cfg["seed"] + index * 1000 + 500)
            results.append(dict(system=name, K=k, H=h, mapping_hash=mapping.mapping_hash,
                                membership=mapping.membership, validation_reconstruction_nm2=error,
                                test=scores, eval_seconds=elapsed))
    dump(Path("results/M2_cg_ae_mapping.json"), {"git_commit": commit, "config": cfg, "cohort": chosen,
         "name": "local hard CG encoder and linear reconstruction selection + shared fitting protocol",
         "results": results})


if __name__ == "__main__":
    main()
