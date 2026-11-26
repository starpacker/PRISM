"""Nested development exposure and ranking diagnostics, with the final split closed."""
import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import tomllib

import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestRegressor

from prism.data import inspect_atlas
from prism.rollout_fit import refit_mean
from prism.selection import choose, features
from prism.shared import SharedTransition
from prism.splits import purged_ranges, stable_rank
from prism.tasks import Budget, observe
from scripts.audit_data import dump
from scripts.run_atlas_pilot import geometry_readout, load, score
from scripts.run_prism_pilot import fit_target_probe, load_systems, static_calibration, train_shared


def register(cohort, registry, local, run_name):
    path = Path("runs/training_scale") / f"{run_name}_manifest.jsonl"
    path.parent.mkdir(exist_ok=True, parents=True)
    rows, labels, ranges = [], {}, {}
    for entry in cohort:
        key, split = entry["system"], entry["split"]
        if split == "test":
            continue
        print("register", key, flush=True)
        pdb = Path(local["paths"]["atlas"]) / key / f"{key}.pdb"
        if sha256(pdb.read_bytes()).hexdigest() != registry[key]["reference_sha256"]:
            raise ValueError(f"frozen PDB mismatch: {key}")
        labels[f"ATLAS:{key}"] = {"tasks": registry[key]["tasks"]}
        for i in ((1, 2, 3) if split == "validation" else (1, 2)):
            r = inspect_atlas(pdb, i)
            row = asdict(r)
            row.update(path=str(r.path), topology=str(r.topology))
            rows.append(row)
            if i == 1:
                policy = local["smoke"]
                ranges[key] = purged_ranges((r.n_frames-1)//policy["atlas_stride"]+1,
                                            policy["max_history"], policy["max_horizon_frames"])
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return list(load_systems(tomllib.loads(Path("configs/m2_atlas.toml").read_text()), labels, path,
                             {r["system"]: r["split"] for r in cohort if r["split"] != "test"})), ranges, path


def forecast(system, sample, starts, cfg, dt, weights, noise, slopes, seed, *, expanded=False):
    bank = system.candidates
    arms, seconds = [], []
    for c, graph in zip(bank, system.graphs, strict=True):
        model = SharedTransition(graph, c.history, dt, weights, noise, expanded=expanded)
        metrics, _, seconds_used = score(model, c.mapping, static_calibration(system, c, system.tasks, slopes),
                                          system.tasks, sample, system.masses, c.history, cfg, starts, seed)
        arms.append(metrics)
        seconds.append(seconds_used)
    return arms, seconds


def rank_labels(system, samples, results, dt, cfg, slopes):
    train, val = samples
    history = max(cfg["histories"])
    records = []
    probe = {}
    for c, measured in zip(system.candidates, results, strict=True):
        z_train, z_val = (c.mapping.apply(s[1]) for s in (train, val))
        for task in system.tasks:
            x, z = (geometry_readout(task, coords, c.mapping) for coords in (z_train, z_val))
            y, ref = (observe(task, a, system.masses, res) for a, res in (train, val))
            for horizon in cfg["horizons_steps"]:
                risk = measured[task.name][horizon]["primary"]
                identity = (c.mapping.mapping_hash, task.name, horizon)
                short = fit_target_probe(x, z, y, ref, c.history, history, horizon, slopes[task.operator][1])
                probe.setdefault(identity, {})[c.history] = short
                if risk is not None:
                    feature = features(c, replace(task, horizon_ns=horizon * dt), system.reference, dt)
                    records.append((feature, risk, identity, c.history))
    return [(x, y, max(0., probe[key][h] - probe[key][history]), (system.key, *key[1:]))
            for x, y, key, h in records]


def relative_targets(risk, groups):
    groups_to_index = {}
    for index, key in enumerate(groups):
        groups_to_index.setdefault(key, []).append(index)
    target = np.empty(len(risk))
    for idx in groups_to_index.values():
        ranks = rankdata(np.array(risk)[idx], method="average")
        target[idx] = (ranks - .5) / len(ranks)
    return target


def fit_rank(labels, cfg, *, relative=False):
    x, risk, closure, groups = zip(*labels, strict=True)
    targets = [risk, closure]
    if relative:
        targets.append(relative_targets(risk, groups))
    models = [RandomForestRegressor(n_estimators=cfg["num_trees"], min_samples_leaf=cfg["min_leaf"],
                                    random_state=cfg["rank_seed"], n_jobs=1)
              for _ in targets]
    for model, target in zip(models, targets, strict=True):
        model.fit(x, target)
    return models


def decisions(system, models, val, cfg, scale, dt):
    bank = system.candidates
    for horizon in cfg["horizons_steps"]:
        x = [[features(c, replace(t, horizon_ns=horizon * dt), system.reference, dt) for c in bank]
             for t in system.tasks]
        risk, closure = (np.array([model.predict(row) for row in x]) for model in models[:2])
        relative = np.array([models[2].predict(row) for row in x]) if len(models) == 3 else None
        for cap in scale["budgets"]:
            budget = Budget(max(cfg["beads"]), max(cfg["histories"]), cap)
            for j, task in enumerate(system.tasks):
                base = risk.mean(axis=0)
                selected = risk[j] + scale["closure_weight"] * closure[j]
                arms = ["joint", "universal", "fixed", "space_only", "time_only", "no_closure", "r1_search"]
                if relative is not None:
                    arms.append("relative_rank")
                for arm in arms:
                    if arm == "r1_search":
                        values = [m[task.name][horizon]["primary"] for m in val]
                        if not any(v is not None and budget.allows(c.mapping.K, c.history)
                                   for c, v in zip(bank, values, strict=True)):
                            continue
                        choice = choose(bank, [np.inf if v is None else v for v in values], budget, "joint")
                    elif arm == "relative_rank":
                        choice = choose(bank, relative[j], budget, "joint")
                    elif arm == "no_closure":
                        choice = choose(bank, risk[j], budget, "joint")
                    else:
                        choice = choose(bank, selected, budget, arm, base)
                    yield task.name, horizon, cap, arm, choice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--relative-rank", action="store_true")
    parser.add_argument("--rollout-fit", action="store_true")
    args = parser.parse_args()
    if args.expanded and (args.relative_rank or args.rollout_fit):
        parser.error("--expanded runs as a separate experimental variation")
    run_name = "relative_rank" if args.relative_rank else ("expanded_basis" if args.expanded else "training_scale")
    if args.rollout_fit:
        run_name = "rollout_relative" if args.relative_rank else "rollout_fit"
    cfg = tomllib.loads(Path("configs/m2_atlas.toml").read_text())
    scale = tomllib.loads(Path("configs/phase3_scaling.toml").read_text())
    local = tomllib.loads(Path("configs/local.toml").read_text())
    cohort_path = Path("data/splits/atlas_phase2_cohort.json")
    registry = Path("data/splits/atlas_phase2_tasks.json")
    cohort = json.loads(cohort_path.read_bytes())["cohort"]
    systems, ranges, manifest = register(cohort, json.loads(registry.read_bytes())["systems"], local, run_name)
    train = sorted((s for s in systems if s.split == "train"), key=lambda s: stable_rank(scale["seed"], s.key))
    validation = [s for s in systems if s.split == "validation"]
    stride = local["smoke"]["atlas_stride"]
    dt = train[0].ensemble[1].dt_ns * stride
    block = max(cfg["histories"]) + max(cfg["horizons_steps"])
    start_val = ((np.arange(cfg["validation_starts"]) + 1) * block - max(cfg["horizons_steps"]) - 1).tolist()
    start_r3 = ((np.arange(cfg["starts"]) + 1) * block - max(cfg["horizons_steps"]) - 1).tolist()
    data = {}
    for s in systems:
        print("load", s.key, flush=True)
        fit, (lo, hi) = ranges[s.key]
        length = cfg["validation_starts"] * block
        if lo + length > hi or cfg["fit_frames_per_replica"] > fit[1]:
            raise ValueError(f"invalid frame window: {s.key}")
        # Final test systems were removed before trajectory registration.
        v = load(s.ensemble[1], np.arange(lo, lo+length)*stride, s.masses, s.residue_ids)
        t = (load(s.ensemble[2], np.arange(cfg["fit_frames_per_replica"])*stride, s.masses, s.residue_ids)
             if s.split == "train" else None)
        r = (load(s.ensemble[3], np.arange(cfg["starts"]*block)*stride, s.masses, s.residue_ids)
             if s.split == "validation" else None)
        data[s.key] = t, v, r
    out = dict(code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               pilot=cfg, config=scale, cohort_sha256=sha256(cohort_path.read_bytes()).hexdigest(),
               manifest_sha256=sha256(manifest.read_bytes()).hexdigest(), label_sha256=sha256(registry.read_bytes()).hexdigest(),
               train_order=[s.key for s in train], validation_keys=[s.key for s in validation],
               arms=[], rows=[])
    output = Path(f"results/phase3_{run_name}.json")
    for n in ([max(scale["sizes"])] if args.expanded or args.relative_rank or args.rollout_fit else scale["sizes"]):
        print("scale", n, flush=True)
        begin = time.perf_counter()
        weights, noise, slopes = train_shared(train[:n], cfg, {"transition_ridge":scale["ridge"]}, stride, dt, expanded=args.expanded)
        refit = None
        if args.rollout_fit:
            weights, refit = refit_mean(weights, train[:n], data, dt, steps=4, examples=12, max_nfev=24,
                                       seed=scale["seed"] + 509)
        metadata = dict(transition_systems=n, rollout_refit=refit, expanded_basis=args.expanded, transition_seconds=time.perf_counter()-begin,
                        weights=weights.tolist(), noise=noise, slopes=slopes)
        teach = {}
        for s in train[:n]:
            t, v, _ = data[s.key]
            stats, _ = forecast(s, v, start_val, cfg, dt, weights, noise, slopes, scale["seed"], expanded=args.expanded)
            teach[s.key] = rank_labels(s, (t, v), stats, dt, cfg, slopes)
        ranks = [m for m in scale["sizes"] if m <= n] if n == max(scale["sizes"]) else [n]
        fits = {}
        for m in ranks:
            samples = [item for s in train[:m] for item in teach[s.key]]
            begin = time.perf_counter()
            fits[m] = fit_rank(samples, scale, relative=args.relative_rank)
            out["arms"].append(dict(metadata, ranking_systems=m, labels=len(samples),
                                    ranking_seconds=time.perf_counter()-begin))
        for s in validation:
            _, v, r3 = data[s.key]
            val, _ = forecast(s, v, start_val, cfg, dt, weights, noise, slopes, scale["seed"], expanded=args.expanded)
            choices = [(m, *r) for m, model in fits.items() for r in decisions(s, model, val, cfg, scale, dt)]
            # No R3 scores enter any choice.
            final, cost = forecast(s, r3, start_r3, cfg, dt, weights, noise, slopes, scale["seed"]+43, expanded=args.expanded)
            for m, task, horizon, cap, method, i in choices:
                c = s.candidates[i]
                out["rows"].append(dict(system=s.key, transition_systems=n, ranking_systems=m, task=task,
                                        horizon_steps=horizon, cap=cap, method=method, K=c.mapping.K, H=c.history,
                                        mapping_hash=c.mapping.mapping_hash, score_seconds=cost[i],
                                        r1=val[i][task][horizon]["primary"], **final[i][task][horizon]))
        dump(output, out)


if __name__ == "__main__":
    main()
