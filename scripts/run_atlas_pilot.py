"""Replica-disjoint ATLAS comparison with validation-only mapping selection."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import tomllib

import numpy as np
from scipy.linalg import eigh

from prism.data import Replica, atom_metadata
from prism.dynamics import LinearDynamics, generate
from prism.metrics import path_metrics
from prism.projector import MappingSpec
from prism.tasks import TaskSpec, observe
from scripts.audit_data import dump
from scripts.run_e0 import geometry_readout, load


def candidates(masses, beads, tasks, seed):
    yield "uniform", MappingSpec.uniform(masses, beads)
    rng = np.random.default_rng(seed)
    n = len(masses)
    seen = set()

    def add(boundaries):
        parts = np.split(np.arange(n), sorted(boundaries))
        mapping = MappingSpec(tuple(tuple(map(int, p)) for p in parts), tuple(map(float, masses)))
        return mapping

    def ranked(priority):
        # Refine a legal interval by its highest-priority interior boundary.
        bounds = []
        while len(bounds) < beads - 1:
            open_intervals = list(zip([0, *sorted(bounds)], [*sorted(bounds), n], strict=True))
            options = [(priority[j], min(j - lo, hi - j), -j, j)
                       for lo, hi in open_intervals for j in range(lo + 1, hi)]
            bounds.append(max(options)[-1])
        return add(bounds)

    for _ in range(3):
        mapping = add(rng.choice(np.arange(1, n), beads - 1, replace=False))
        if mapping.mapping_hash not in seen:
            yield "random", mapping
            seen.add(mapping.mapping_hash)
    for task in tasks:
        if not task.pairs:
            continue
        query = np.array(task.pairs).ravel()
        distances = abs(np.arange(n)[:, None] - query[None, :]).min(axis=1)
        priority = -distances + rng.uniform(0, .01, n)
        mapping = ranked(priority)
        if mapping.mapping_hash not in seen:
            yield "static_query_proposal", mapping
            seen.add(mapping.mapping_hash)


def vamp2(paths, lag, rank=4):
    k = paths[0].shape[1]
    i, j = np.triu_indices(k, 1)
    features = [np.linalg.norm(path[:, i] - path[:, j], axis=-1) for path in paths]
    x = np.concatenate([f[:-lag] for f in features])
    y = np.concatenate([f[lag:] for f in features])
    x -= x.mean(axis=0)
    y -= y.mean(axis=0)
    cx, cy = (a.T @ a / len(a) for a in (x, y))
    cxy = x.T @ y / len(x)

    def white(cov):
        values, vectors = eigh(cov)
        return (vectors / np.sqrt(np.maximum(values, 1e-7))) @ vectors.T

    singular = np.linalg.svd(white(cx) @ cxy @ white(cy), compute_uv=False)
    return float((singular[:rank] ** 2).sum())


def fit_trial(mapping, history, train, tasks, ridge):
    z = [mapping.apply(res) for _, res in train]
    model = LinearDynamics.fit(z, history, ridge, mapping.masses)
    readouts = {}
    for task in tasks:
        observed = np.concatenate([observe(task, a, masses, r) for (a, r), masses in train.references])
        geometric = np.concatenate([geometry_readout(task, x, mapping) for x in z])
        coef = np.linalg.lstsq(np.column_stack((np.ones(len(geometric)), geometric)), observed, rcond=1e-10)[0]
        readouts[task.name] = (coef, float(observed.std()))
    return model, readouts


class TrainTrajectories(list):
    def __init__(self, trajectories, masses):
        super().__init__(trajectories)
        self.references = [(trajectory, masses) for trajectory in trajectories]


def score(model, mapping, readouts, tasks, holdout, masses, history, cfg, starts, seed):
    atom, res = holdout
    steps = max(cfg["horizons_steps"])
    index = np.asarray(starts)
    init_idx = index[:, None] - np.arange(history - 1, -1, -1)[None]
    future_idx = index[:, None] + np.arange(1, steps + 1)[None]
    begin = time.perf_counter()
    init = mapping.apply(res[init_idx])
    draws = np.stack([generate(model, h, steps, cfg["rollouts"], seed + i) for i, h in enumerate(init)])
    results, outputs = {}, {}
    for task in tasks:
        ref = observe(task, atom, masses, res)[future_idx]
        coef, scale = readouts[task.name]
        predicted = coef[0] + coef[1] * geometry_readout(task, draws, mapping)
        projected = coef[0] + coef[1] * geometry_readout(task, mapping.apply(res[future_idx]), mapping)
        vals = {}
        for length in cfg["horizons_steps"]:
            metrics = path_metrics(ref[:, :length], predicted[:, :, :length], scale,
                                   [lag for lag in cfg["acf_lags"] if lag < length])
            metrics["readout_mae"] = float(abs(ref[:, :length] - projected[:, :length]).mean())
            w1, acf = metrics["w1_normalized"], metrics["acf_rmse"]
            metrics["primary"] = (w1 + acf) / 2 if w1 is not None and acf is not None else None
            vals[length] = metrics
        results[task.name] = vals
        outputs[task.name] = {"reference": ref, "generated": predicted}
    return results, outputs, time.perf_counter() - begin


def closure(model_short, model_long, coords):
    def error(model):
        h = model.history
        inputs = np.stack([coords[i:i + len(coords) - h] for i in range(h)], axis=1)
        centered = (inputs - model.mean).transpose(0, 3, 1, 2).reshape(len(inputs), 3, -1)
        pred = (centered @ model.coefficients).transpose(0, 2, 1) + model.mean
        return float(np.mean((coords[h:] - pred)[model_long.history - h:]**2))
    return error(model_short) - error(model_long)


def main():
    local = tomllib.loads(Path("configs/local.toml").read_text())
    cfg = tomllib.loads(Path("configs/m2_atlas.toml").read_text())
    stride = local["smoke"]["atlas_stride"]
    manifest = Path("data/manifests/smoke.jsonl")
    groups = defaultdict(dict)
    for row in map(json.loads, manifest.read_text().splitlines()):
        if row["dataset"] == "ATLAS":
            groups[row["system"]][row["replicate"]] = row
    label_data = json.loads(Path("results/M0_reference_samples.json").read_text())
    results, path_examples = [], {}
    for system_index, (system, rows) in enumerate(sorted(groups.items())):
        print(system, flush=True)
        replicas = {i: Replica(**{key: (Path(row[key]) if key in ("path", "topology") else row[key])
                                    for key in Replica.__dataclass_fields__}) for i, row in rows.items()}
        masses, units, _ = atom_metadata(replicas[1])
        res_mass = np.bincount(units, weights=masses)
        tasks = [TaskSpec(**t) for t in label_data[f"ATLAS:{system}"]["tasks"]]
        train_count = cfg["fit_frames_per_replica"]
        fit_range, select_range = rows[1]["fit_select_ranges"]
        block = max(cfg["histories"]) + max(cfg["horizons_steps"])
        used = block * cfg["starts"]
        if train_count > fit_range[1] or select_range[0] + used > select_range[1]:
            raise ValueError("registered train and validation ranges do not support candidate grid")
        starts = (np.arange(cfg["starts"]) * block + max(cfg["histories"]) - 1).tolist()
        train_frame_ids = np.arange(train_count) * stride
        val_frame_ids = (np.arange(used) + select_range[0]) * stride
        test_frame_ids = np.arange(used) * stride
        train = TrainTrajectories([load(replicas[i], train_frame_ids, masses, units) for i in (1, 2)], masses)
        validation = load(replicas[1], val_frame_ids, masses, units)
        candidates_by_k = {k: list(candidates(res_mass, k, tasks, cfg["candidate_seed"] + system_index))
                           for k in cfg["beads"]}
        candidates_by_k[len(res_mass)] = [("full_residue", MappingSpec.uniform(res_mass, len(res_mass)))]
        trained = []
        seed = cfg["seed"] + system_index * 1000
        for k, bank in candidates_by_k.items():
            for kind, mapping in bank:
                vscore = vamp2([mapping.apply(r) for _, r in train], cfg["vamp_lag"]) if kind != "full_residue" else None
                models = {}
                for h in cfg["histories"]:
                    before = time.perf_counter()
                    models[h] = (fit_trial(mapping, h, train, tasks, cfg["ridge"]), time.perf_counter() - before)
                short, long = cfg["histories"]
                gap = closure(models[short][0][0], models[long][0][0], mapping.apply(validation[1]))
                for h, ((model, readouts), train_seconds) in models.items():
                    val, _, val_seconds = score(model, mapping, readouts, tasks, validation, masses, h,
                                               cfg, starts, seed)
                    trained.append(dict(mapping=mapping, kind=kind, H=h, model=model, readouts=readouts,
                                        validation=val, vamp2=vscore, closure_state_gap=gap if h == short else 0.,
                                        train_seconds=train_seconds, validation_seconds=val_seconds))
        choices = []
        for k in cfg["beads"]:
            for h in cfg["histories"]:
                bank = [c for c in trained if c["mapping"].K == k and c["H"] == h]
                fixed = next(c for c in bank if c["kind"] == "uniform")
                vamp = max(bank, key=lambda c: c["vamp2"])
                for horizon in cfg["horizons_steps"]:
                    def loss(c, names):
                        vals = [c["validation"][name][horizon]["primary"] for name in names]
                        return np.mean([v if v is not None else np.inf for v in vals])
                    universal = min(bank, key=lambda c: loss(c, [t.name for t in tasks]))
                    for task in tasks:
                        task_best = min(bank, key=lambda c: loss(c, [task.name]))
                        for name, candidate in (("fixed", fixed), ("vamp_cg", vamp), ("universal", universal),
                                                ("task_selected", task_best)):
                            choices.append((name, task.name, horizon, candidate))
        for c in trained:
            if c["kind"] == "full_residue":
                for task in tasks:
                    for horizon in cfg["horizons_steps"]:
                        choices.append(("full_residue", task.name, horizon, c))
        chosen_ids = {(c["mapping"].mapping_hash, c["H"]) for _, _, _, c in choices}
        test = load(replicas[3], test_frame_ids, masses, units)
        test_scores = {}
        for c in trained:
            key = (c["mapping"].mapping_hash, c["H"])
            if key in chosen_ids:
                vals, paths, seconds = score(c["model"], c["mapping"], c["readouts"], tasks, test,
                                             masses, c["H"], cfg, starts, seed + 500)
                test_scores[key] = vals, seconds
                if system_index == 0:
                    path_examples[f"{key[0]}/{key[1]}"] = {
                        t: {role: np.where(np.isfinite(v), v, None).tolist() for role, v in p.items()}
                        for t, p in paths.items()
                    }
            results.append(dict(system=system, kind=c["kind"], K=c["mapping"].K, H=c["H"],
                                mapping=c["mapping"].membership, mapping_hash=key[0], seed=seed,
                                validation=c["validation"], vamp2_train=c["vamp2"],
                                closure_state_gap_nm2=c["closure_state_gap"],
                                train_seconds=c["train_seconds"], validation_seconds=c["validation_seconds"]))
        for method, task, horizon, c in choices:
            mapping, h = c["mapping"], c["H"]
            measurements, seconds = test_scores[mapping.mapping_hash, h]
            results.append(dict(system=system, method=method, selected_for_task=task, K=mapping.K, H=h,
                                dt_ns=stride * replicas[3].dt_ns, horizon_steps=horizon,
                                mapping_hash=mapping.mapping_hash, seed=seed + 500,
                                test_rollout_and_eval_seconds=seconds,
                                test_cross_task={t.name: measurements[t.name][horizon] for t in tasks}))
    dump(Path("results/M2_atlas_pilot.json"), {
        "config": cfg, "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "manifest_sha256": sha256(manifest.read_bytes()).hexdigest(),
        "protocol": "observed-history within-protein replica split",
        "results": results, "first_system_task_paths": path_examples,
    })


if __name__ == "__main__":
    main()
