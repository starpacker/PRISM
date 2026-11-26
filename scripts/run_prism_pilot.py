"""Learn a budgeted space/history selector and evaluate on held-out protein groups."""
from collections import defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tomllib

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from prism.data import Replica, atom_metadata
from prism.geometry import residue_centers
from prism.selection import Candidate, choose, features
from prism.shared import CoarseGraph, SharedTransition, TransitionFit
from prism.tasks import Budget, TaskSpec, observe
from scripts.audit_data import dump, static_xyz
from scripts.run_atlas_pilot import candidates, geometry_readout, load, score


@dataclass
class System:
    key: str
    split: str
    ensemble: dict
    masses: np.ndarray
    residue_ids: np.ndarray
    reference: np.ndarray
    static_atoms: np.ndarray
    tasks: list
    candidates: list
    graphs: list


def static_calibration(system, c, tasks, slopes):
    readouts = {}
    for task in tasks:
        mapping = c.mapping
        geo = geometry_readout(task, mapping.apply(system.reference), mapping)
        real = observe(task, system.static_atoms, system.masses, system.reference)
        slope, scale = slopes[task.operator]
        readouts[task.name] = (np.array([real - slope * geo, slope]), scale)
    return readouts


def load_systems(cfg, labels, manifest, splits):
    rows = defaultdict(dict)
    for row in map(json.loads, manifest.read_text().splitlines()):
        if row["dataset"] == "ATLAS":
            rows[row["system"]][row["replicate"]] = row
    for index, (key, ensemble) in enumerate(sorted(rows.items())):
        replicas = {i: Replica(**{field: Path(row[field]) if field in ("path", "topology") else row[field]
                                    for field in Replica.__dataclass_fields__}) for i, row in ensemble.items()}
        masses, residue_ids, _ = atom_metadata(replicas[1])
        atoms = static_xyz(replicas[1])
        reference = residue_centers(atoms, masses, residue_ids)
        residue_mass = np.bincount(residue_ids, weights=masses)
        tasks = [TaskSpec(**t) for t in labels[f"ATLAS:{key}"]["tasks"]]
        pairs = [(kind, mapping) for k in cfg["beads"]
                 for kind, mapping in candidates(residue_mass, k, tasks, cfg["candidate_seed"] + index)]
        bank = [Candidate(mapping, h, kind) for kind, mapping in pairs for h in cfg["histories"]]
        graphs = [CoarseGraph.build(c.mapping.apply(reference), c.mapping.masses) for c in bank]
        yield System(key, splits[key], replicas, masses, residue_ids, reference, atoms, tasks, bank, graphs)


def model_reference(c, reference):
    return c.mapping.apply(reference)


def train_shared(systems, cfg, m3, stride, dt, *, expanded=False):
    fit = TransitionFit(expanded=expanded)
    accumulators = defaultdict(lambda: np.zeros(4))
    fit_frames = np.arange(cfg["fit_frames_per_replica"]) * stride
    for system in systems:
        print("fit", system.key, flush=True)
        all_train = [load(system.ensemble[i], fit_frames, system.masses, system.residue_ids) for i in (1, 2)]
        for c, graph in zip(system.candidates, system.graphs, strict=True):
            for atoms, residues in all_train:
                z = c.mapping.apply(residues)
                fit.add(z, graph, c.history, dt)
                if c.history != min(cfg["histories"]):
                    continue
                for task in system.tasks:
                    y = observe(task, atoms, system.masses, residues)
                    g = geometry_readout(task, z, c.mapping)
                    gs = geometry_readout(task, model_reference(c, system.reference), c.mapping)
                    ys = observe(task, system.static_atoms, system.masses, system.reference)
                    x, target = g - gs, y - ys
                    accumulators[task.operator] += [(x * target).mean(), (x*x).mean(), y.var(), 1]
    slopes = {name: (a / (b + 1e-8 * n), float(np.sqrt(c / n)))
              for name, (a, b, c, n) in accumulators.items()}
    weights, noise = fit.finalize(m3["transition_ridge"])
    return weights, noise, slopes


def fit_target_probe(train_path, validation_path, target_train, target_val, h, hmax, horizon, scale):
    def design(x, target):
        stop = len(x) - horizon
        windows = np.stack([x[hmax - h + i:stop - h + 1 + i] for i in range(h)], axis=1)
        return np.column_stack([np.ones(len(windows)), windows]), target[hmax - 1 + horizon:]
    x, y = design(train_path, target_train)
    xx = x.T @ x / len(x)
    coeff = np.linalg.solve(xx + 1e-5 * np.eye(len(xx)), x.T @ y / len(y))
    z, future = design(validation_path, target_val)
    return float(np.mean((z @ coeff - future)**2) / max(scale**2, 1e-12))


def main():
    if not Path("results/M2_atlas_pilot.json").is_file():
        raise RuntimeError("complete the registered M2 rollout pilot first")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    cfg = tomllib.loads(Path("configs/m2_atlas.toml").read_text())
    m3 = tomllib.loads(Path("configs/m3_atlas.toml").read_text())
    local = tomllib.loads(Path("configs/local.toml").read_text())
    manifest = Path("data/manifests/smoke.jsonl")
    labels = json.loads(Path("results/M0_reference_samples.json").read_text())
    split_path = Path("data/splits/smoke.json")
    splits = {r["system"]: r["split"] for r in json.loads(split_path.read_text()) if r["dataset"] == "ATLAS"}
    systems = list(load_systems(cfg, labels, manifest, splits))
    stride = local["smoke"]["atlas_stride"]
    dt = stride * systems[0].ensemble[1].dt_ns
    weights, noise, slopes = train_shared([s for s in systems if s.split == "train"], cfg, m3, stride, dt)
    hmax = max(cfg["histories"])
    block = hmax + max(cfg["horizons_steps"])
    val_starts = np.arange(cfg["validation_starts"]) * block + hmax - 1
    measurements, design, risks, closure_labels, probe_labels = [], [], [], [], []
    for system in systems:
        if system.split != "train":
            continue
        print("rank labels", system.key, flush=True)
        row = next(r for r in map(json.loads, manifest.read_text().splitlines())
                   if r["system"] == system.key and r["dataset"] == "ATLAS" and r["replicate"] == 1)
        start, stop = row["fit_select_ranges"][1]
        vt = np.arange(start, start + block * cfg["validation_starts"]) * stride
        if vt[-1] >= stop * stride:
            raise ValueError("candidate selection falls outside registered split")
        train = load(system.ensemble[2], np.arange(cfg["fit_frames_per_replica"]) * stride,
                     system.masses, system.residue_ids)
        val = load(system.ensemble[1], vt, system.masses, system.residue_ids)
        probes = defaultdict(dict)
        candidates_val = []
        for c, graph in zip(system.candidates, system.graphs, strict=True):
            readout = static_calibration(system, c, system.tasks, slopes)
            model = SharedTransition(graph, c.history, dt, weights, noise)
            stats, _, seconds = score(model, c.mapping, readout, system.tasks, val, system.masses, c.history,
                                      cfg, val_starts.tolist(), m3["seed"])
            candidates_val.append((c, stats, seconds))
            geom_fit = c.mapping.apply(train[1])
            geom_val = c.mapping.apply(val[1])
            for task in system.tasks:
                for horizon in cfg["horizons_steps"]:
                    key = c.mapping.mapping_hash, task.name, horizon
                    train_geo = geometry_readout(task, geom_fit, c.mapping)
                    val_geo = geometry_readout(task, geom_val, c.mapping)
                    y_fit = observe(task, train[0], system.masses, train[1])
                    y_val = observe(task, val[0], system.masses, val[1])
                    probes[key][c.history] = fit_target_probe(train_geo, val_geo, y_fit, y_val, c.history,
                                                            hmax, horizon, readout[task.name][1])
        for c, stats, elapsed in candidates_val:
            for task in system.tasks:
                for horizon in cfg["horizons_steps"]:
                    t = replace(task, horizon_ns=horizon * dt)
                    risk = stats[task.name][horizon]["primary"]
                    key = c.mapping.mapping_hash, task.name, horizon
                    gap = probes[key][c.history] - probes[key][hmax]
                    measurements.append(dict(system=system.key, mapping_hash=key[0], task=task.name,
                                             horizon_steps=horizon, H=c.history, K=c.mapping.K, risk=risk,
                                             closure_gap=gap, cpu_seconds=elapsed))
                    if risk is not None:
                        design.append(features(c, t, system.reference, dt))
                        risks.append(risk)
                        closure_labels.append(max(0, gap))
                        probe_labels.append(probes[key][c.history])
    forest_settings = dict(n_estimators=m3["selector_trees"], min_samples_leaf=m3["minimum_leaf"],
                           random_state=m3["seed"], n_jobs=1)
    path_model = RandomForestRegressor(**forest_settings).fit(design, risks)
    closure_model = RandomForestRegressor(**forest_settings).fit(design, closure_labels)
    probe_model = RandomForestRegressor(**forest_settings).fit(design, probe_labels)
    checkpoint = Path("runs/M3_prism_atlas/selector.joblib")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"path": path_model, "closure": closure_model, "probe": probe_model,
                 "transition_weights": weights, "noise": noise, "slopes": slopes,
                 "commit": commit, "config": m3, "pilot_config": cfg}, checkpoint)
    results = []
    examples = {}
    for system in systems:
        if system.split != "test":
            continue
        print("frozen test", system.key, flush=True)
        starts = np.arange(cfg["starts"]) * block + hmax - 1
        decisions = []
        bank = system.candidates
        for horizon in cfg["horizons_steps"]:
            feature_rows = [[features(c, replace(task, horizon_ns=horizon * dt), system.reference, dt)
                             for c in bank] for task in system.tasks]
            base = np.stack([path_model.predict(x) for x in feature_rows])
            closure = np.stack([closure_model.predict(x) for x in feature_rows])
            preference = base + m3["closure_weight"] * closure
            common = base.mean(axis=0)
            predictive_probe = np.stack([probe_model.predict(x) for x in feature_rows])
            for cap in m3["max_coordinate_scalars"]:
                budget = Budget(max(cfg["beads"]), hmax, cap)
                for index, task in enumerate(system.tasks):
                    for method in ("joint", "fixed", "universal", "space_only", "time_only",
                                   "space_then_time", "time_then_space", "no_closure", "no_rollout_loss"):
                        if method == "no_closure":
                            choice = choose(bank, base[index], budget, "joint", common)
                        elif method == "no_rollout_loss":
                            choice = choose(bank, predictive_probe[index] + m3["closure_weight"] * closure[index],
                                            budget, "joint", common)
                        else:
                            choice = choose(bank, preference[index], budget, method, common)
                        assert budget.allows(bank[choice].mapping.K, bank[choice].history)
                        decisions.append((choice, method, task.name, horizon, cap, float(preference[index, choice])))
        windows = load(system.ensemble[3], np.arange(cfg["starts"] * block) * stride,
                       system.masses, system.residue_ids)
        outputs = {}
        for idx in sorted({i for i, *_ in decisions}):
            c, graph = bank[idx], system.graphs[idx]
            transition = SharedTransition(graph, c.history, dt, weights, noise)
            readout = static_calibration(system, c, system.tasks, slopes)
            stats, samples, secs = score(transition, c.mapping, readout, system.tasks, windows, system.masses,
                                         c.history, cfg, starts.tolist(), m3["seed"] + 200)
            outputs[idx] = (stats, secs)
            if not examples:
                examples = {"system": system.key, "mapping_hash": c.mapping.mapping_hash, "history": c.history,
                            "tasks": {key: {a: np.where(np.isfinite(v), v, None).tolist() for a, v in p.items()}
                                      for key, p in samples.items()}}
        for idx, method, task, horizon, cap, predicted in decisions:
            c = bank[idx]
            stats, elapsed = outputs[idx]
            results.append(dict(system=system.key, method=method, task=task, horizon_steps=horizon, dt_ns=dt,
                                max_coordinate_scalars=cap, K=c.mapping.K, H=c.history,
                                mapping_hash=c.mapping.mapping_hash, membership=c.mapping.membership,
                                predicted_risk=predicted, eval_seconds=elapsed, **stats[task][horizon]))
    dump(Path("results/M3_prism_atlas.json"), {
        "git_commit": commit, "config": m3, "pilot_config": cfg, "device": "CPU", "precision": "float64",
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "manifest_sha256": sha256(manifest.read_bytes()).hexdigest(),
        "split_sha256": sha256(split_path.read_bytes()).hexdigest(),
        "training_systems": [s.key for s in systems if s.split == "train"],
        "test_systems": [s.key for s in systems if s.split == "test"],
        "shared_transition_weights": weights.tolist(), "shared_transition_noise": noise,
        "train_only_static_readout": slopes, "training_risk_labels": measurements,
        "heldout": results, "first_heldout_example": examples,
    })


if __name__ == "__main__":
    main()
