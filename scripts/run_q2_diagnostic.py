"""Disentangle Q2 endpoint geometry, finite memory, and map selection."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import tomllib

import numpy as np

from prism.context import context_boundaries
from prism.data import Replica, atom_metadata, read_sample
from prism.dynamics import LinearDynamics, generate
from prism.geometry import residue_centers
from prism.metrics import path_metrics
from prism.projector import MappingSpec
from prism.tasks import TaskSpec
from scripts.audit_data import dump, static_xyz
from scripts.run_e0 import geometry_readout


def map_bank(weights, static, k, task):
    endpoints, = task.pairs
    residues = np.arange(len(weights))
    distances = np.linalg.norm(static[:, None] - static[list(endpoints)], axis=-1).min(axis=1)
    priority = {
        "endpoint_uniform": None,
        "endpoint_sequence": -abs(residues[:, None] - endpoints).min(axis=1),
        "endpoint_geometry": -distances,
        "endpoint_distributed": distances,
    }
    yield "uniform", MappingSpec.uniform(weights, k)
    seen = set()
    for name, p in priority.items():
        mapping = MappingSpec.with_singletons(weights, k, endpoints, p)
        if mapping.mapping_hash not in seen:
            yield name, mapping
            seen.add(mapping.mapping_hash)


def load_centers(replica, indices, masses, units):
    centers = residue_centers(read_sample(replica, indices).xyz_nm, masses, units)
    return centers - np.average(centers, axis=1, weights=np.bincount(units, weights=masses))[:, None]


def distance(task, coords):
    (a, b), = task.pairs
    return np.linalg.norm(coords[..., a, :] - coords[..., b, :], axis=-1)


def train_candidate(mapping, task, train, cfg, seed, *, context=False):
    projected = [mapping.apply(x) for x in train]
    ref = np.concatenate([distance(task, x) for x in train])
    raw = np.concatenate([geometry_readout(task, z, mapping) for z in projected])
    design = np.column_stack((np.ones(len(raw)), raw))
    intercept, slope = np.linalg.lstsq(design, ref, rcond=1e-10)[0]
    scale = float(ref.std())
    models = {}
    elapsed = {}
    hmax = max(cfg["histories"])
    modes = [("h1", 1), ("ordered", hmax), ("shuffled", hmax)]
    if context:
        modes.append(("pooled", hmax))
    for mode, h in modes:
        started = time.perf_counter()
        # All arms fit identical target frames, despite having different lag lengths.
        model = LinearDynamics.fit([z[hmax-h:] for z in projected], h, cfg["ridge"], mapping.masses,
                                   shuffle_seed=seed if mode == "shuffled" else None, pool_past=mode == "pooled")
        models[mode] = model
        elapsed[mode] = time.perf_counter() - started
    return models, (intercept, slope, scale), elapsed


def measure(mapping, task, trained, centers, starts, cfg, split_seed):
    models, (intercept, slope, scale), _ = trained
    steps = max(cfg["horizons_steps"])
    next_frames = starts[:, None] + np.arange(1, steps + 1)
    reference = distance(task, centers)[next_frames]
    mapped = mapping.apply(centers)
    direct = geometry_readout(task, mapped[next_frames], mapping)
    projected = intercept + slope * direct
    output = {}
    paths = {"reference": reference, "projected_direct": direct, "projected_calibrated": projected}
    for mode, model in models.items():
        histories = mapped[starts[:, None] - np.arange(model.history - 1, -1, -1)]
        before = time.perf_counter()
        draws = np.stack([generate(model, history, steps, cfg["rollouts"], split_seed + i,
                                   shuffle_seed=split_seed + 700_000 + i if mode == "shuffled" else None)
                          for i, history in enumerate(histories)])
        predicted = intercept + slope * geometry_readout(task, draws, mapping)
        wall = time.perf_counter() - before
        output[mode] = {}
        paths[mode] = predicted
        for horizon in cfg["horizons_steps"]:
            stats = path_metrics(reference[:, :horizon], predicted[:, :, :horizon], scale,
                                 [lag for lag in cfg["acf_lags"] if lag < horizon])
            w1, acf = stats["w1_normalized"], stats["acf_rmse"]
            stats["primary"] = (w1 + acf) / 2 if w1 is not None and acf is not None else None
            stats["readout_mae_nm"] = float(abs(reference[:, :horizon] - projected[:, :horizon]).mean())
            stats["direct_readout_mae_nm"] = float(abs(reference[:, :horizon] - direct[:, :horizon]).mean())
            stats["seconds_50step_batch"] = wall
            output[mode][horizon] = stats
    return output, paths


def run_system(system, rows, cfg, stride, label_data, seed, *, context=False):
    replicas = {i: Replica(**{name: Path(row[name]) if name in ("path", "topology") else row[name]
                             for name in Replica.__dataclass_fields__}) for i, row in rows.items()}
    masses, units, _ = atom_metadata(replicas[1])
    residue_mass = np.bincount(units, weights=masses)
    static = residue_centers(static_xyz(replicas[1]), masses, units)
    tasks = [TaskSpec(**row) for row in label_data[f"ATLAS:{system}"]["tasks"] if row["operator"] == "pair_distance"]
    hmax = max(cfg["histories"])
    block = hmax + max(cfg["horizons_steps"])
    val_starts = np.arange(cfg["validation_starts"]) * block + hmax - 1
    test_starts = np.arange(cfg["diagnostic_starts"]) * block + hmax - 1
    fit, select = rows[1]["fit_select_ranges"]
    nfit = cfg["fit_frames_per_replica"]
    val_stop = select[0] + cfg["validation_starts"] * block
    if nfit > fit[1] or val_stop > select[1]:
        raise ValueError(f"{system}: diagnostic exceeds locked frame ranges")
    train = [load_centers(replicas[i], np.arange(nfit) * stride, masses, units) for i in (1, 2)]
    validation = load_centers(replicas[1], np.arange(select[0], val_stop) * stride, masses, units)
    pending = []
    choices = []
    for q in tasks:
        for k in cfg["beads"]:
            bank = {}
            maps = list(map_bank(residue_mass, static, k, q))
            if context:
                for horizon in cfg["horizons_steps"]:
                    priority = context_boundaries(train, q.pairs[0], hmax, horizon)
                    proposal = MappingSpec.with_singletons(residue_mass, k, q.pairs[0], priority)
                    maps.append((f"endpoint_learned_{horizon}", proposal))
            for name, mapping in maps:
                trained = train_candidate(mapping, q, train, cfg, seed, context=context)
                validation_scores, _ = measure(mapping, q, trained, validation, val_starts, cfg, seed)
                bank[name] = (mapping, trained, validation_scores)
            for mode in next(iter(bank.values()))[1][0]:
                for horizon in cfg["horizons_steps"]:
                    ranks = [(candidate[2][mode][horizon]["primary"], name) for name, candidate in bank.items()
                             if name.startswith("endpoint") and candidate[2][mode][horizon]["primary"] is not None
                             and (not name.startswith("endpoint_learned") or name == f"endpoint_learned_{horizon}")]
                    choices.append(dict(task=q.name, K=k, mode=mode, horizon=horizon,
                                        endpoint_choice=min(ranks)[1] if ranks else None))
            pending.append((q, k, bank))
    test = load_centers(replicas[3], np.arange(cfg["diagnostic_starts"] * block) * stride, masses, units)
    rows_out = []
    example = {}
    for q, k, bank in pending:
        for name, (mapping, trained, val_scores) in bank.items():
            scores, paths = measure(mapping, q, trained, test, test_starts, cfg, seed + 200_000)
            for mode, modes in scores.items():
                for horizon, score in modes.items():
                    rows_out.append(dict(task=q.name, targets=q.pairs, K=k, map=name, mode=mode,
                                         mapping_hash=mapping.mapping_hash, horizon=horizon,
                                         membership=mapping.membership, fit_seconds=trained[2][mode],
                                         validation=val_scores[mode][horizon], diagnosis_R3=score))
            if not example and name == "endpoint_uniform":
                example = {key: np.where(np.isfinite(value), value, None).tolist() for key, value in paths.items()}
    return dict(system=system, dt_ns=stride * replicas[1].dt_ns, seed=seed, training_replicas=[1, 2],
                fit_raw_range=[0, (nfit - 1) * stride], validation_replica=1,
                validation_raw_anchor_frames=((select[0] + val_starts) * stride).tolist(),
                diagnosis_replica=3, diagnostic_raw_anchor_frames=(test_starts * stride).tolist(),
                validation_choices=choices, rows=rows_out, example=example)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/q2_diagnostic.toml"))
    parser.add_argument("--out", type=Path, default=Path("results/Q2_fixed_mapping_diagnosis.json"))
    parser.add_argument("--context", action="store_true", help="add train-residual proposals and order-invariant memory")
    args = parser.parse_args()
    if args.context and args.out == Path("results/Q2_fixed_mapping_diagnosis.json"):
        parser.error("--context requires a separate --out path")
    cfg = tomllib.loads(args.config.read_text())
    stride = tomllib.loads(Path("configs/local.toml").read_text())["smoke"]["atlas_stride"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    manifest = Path("data/manifests/smoke.jsonl")
    cohort = defaultdict(dict)
    for row in map(json.loads, manifest.read_text().splitlines()):
        if row["dataset"] == "ATLAS":
            cohort[row["system"]][row["replicate"]] = row
    labels = json.loads(Path("results/M0_reference_samples.json").read_text())
    report = dict(config=cfg, git_commit=commit, manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
                  protocol="Retrospective within-protein diagnosis on previously opened systems",
                  context=args.context, systems=[])
    for i, (system, rows) in enumerate(sorted(cohort.items())):
        print(system, flush=True)
        report["systems"].append(run_system(system, rows, cfg, stride, labels, cfg["seed"] + 100 * i, context=args.context))
        temp = args.out.with_suffix(".tmp")
        dump(temp, report)
        temp.replace(args.out)


if __name__ == "__main__":
    main()
