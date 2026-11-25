"""Apply a locally fitted PRISM checkpoint to a static structure and allowed initialization."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import time

import joblib
import mdtraj as md
import numpy as np

from prism.dynamics import generate, generate_cold
from prism.geometry import residue_centers
from prism.selection import Candidate, choose, features
from prism.shared import CoarseGraph, SharedTransition
from prism.tasks import Budget, TaskSpec, observe, reference_tasks
from scripts.audit_data import dump
from scripts.run_atlas_pilot import candidates, geometry_readout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="trusted local joblib checkpoint")
    parser.add_argument("--pdb", type=Path, required=True)
    parser.add_argument("--initial-nm", type=Path, required=True, help="NPY in matching atom order, last frame is time zero")
    query = parser.add_mutually_exclusive_group(required=True)
    query.add_argument("--task", help="Q1, Q2.0, Q2.1, Q3.0 or Q3.1")
    query.add_argument("--task-spec", type=Path, help="JSON with operator and zero-based residue index pairs")
    parser.add_argument("--horizon-ns", type=float, required=True)
    parser.add_argument("--budget", type=int, required=True, help="hard coordinate-history scalar cap")
    parser.add_argument("--protocol", choices=("observed", "cold"), default="observed")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    start = time.perf_counter()
    ckpt = joblib.load(args.checkpoint)
    cfg = ckpt["pilot_config"]
    dt_ns = .1
    steps = round(args.horizon_ns / dt_ns)
    if steps not in cfg["horizons_steps"] or not np.isclose(args.horizon_ns, steps * dt_ns):
        raise ValueError("requested horizon is outside this ATLAS pilot checkpoint")
    static = md.load_pdb(str(args.pdb))
    atom_masses = np.array([atom.element.mass for atom in static.top.atoms])
    positions = static.xyz[0]
    residues = np.array([atom.residue.index for atom in static.top.atoms])
    residue_masses = np.bincount(residues, weights=atom_masses)
    reference = residue_centers(positions, atom_masses, residues)
    tasks = reference_tasks(reference, args.horizon_ns, .8, 4)
    if args.task_spec:
        raw = json.loads(args.task_spec.read_text())
        pairs = tuple(tuple(map(int, pair)) for pair in raw.get("pairs", ()))
        op = raw["operator"]
        lengths_ok = (op == "radius_of_gyration" and not pairs
                      or op in ("pair_distance", "contact") and len(pairs) == 1
                      or op == "contact_fraction" and pairs)
        if not lengths_ok or any(not (0 <= a < b < len(reference)) for a, b in pairs):
            raise ValueError("task-spec has an unsupported operator or residue pairs")
        task = TaskSpec(raw.get("name", op), op, pairs, args.horizon_ns, .8)
        tasks.append(replace(task, operator="pair_distance") if op == "contact" else task)
    else:
        task = next((q for q in tasks if q.name == args.task), None)
    if task is None:
        raise ValueError("query is absent in the registered static task registry for this structure")
    budget = Budget(max(cfg["beads"]), max(cfg["histories"]), args.budget)
    task = replace(task, budget=budget)
    continuous = replace(task, operator="pair_distance") if task.operator == "contact" else task
    bank = [Candidate(mapping, h, kind) for k in cfg["beads"] if k <= len(reference)
            for kind, mapping in candidates(residue_masses, k, tasks, cfg["candidate_seed"])
            for h in cfg["histories"]]
    x = [features(c, continuous, reference, dt_ns) for c in bank]
    risks = ckpt["path"].predict(x) + ckpt["config"]["closure_weight"] * ckpt["closure"].predict(x)
    selected = bank[choose(bank, risks, budget, "joint")]
    mapping = selected.mapping
    graph = CoarseGraph.build(mapping.apply(reference), mapping.masses)
    model = SharedTransition(graph, selected.history, dt_ns, ckpt["transition_weights"], ckpt["noise"])

    required = selected.history if args.protocol == "observed" else 1
    initial = np.load(args.initial_nm, mmap_mode="r", allow_pickle=False)
    if initial.ndim != 3 or initial.shape[1:] != positions.shape or initial.shape[0] < required:
        raise ValueError("initial frames do not match the topology or the selected history")
    observed = mapping.apply(residue_centers(initial[-required:], atom_masses, residues))
    initialize_seconds = time.perf_counter() - start
    start = time.perf_counter()
    if args.protocol == "cold":
        frames = generate_cold(model, observed[0], steps, args.samples, args.seed)
    else:
        frames = generate(model, observed, steps, args.samples, args.seed)
    slope, _ = ckpt["slopes"][continuous.operator]
    y0 = observe(continuous, positions, atom_masses, reference)
    g0 = geometry_readout(continuous, graph.reference, mapping)
    predicted = y0 + slope * (geometry_readout(continuous, frames, mapping) - g0)
    if task.operator == "contact":
        predicted = predicted < task.threshold_nm
    generate_seconds = time.perf_counter() - start
    finite = np.isfinite(frames).all(axis=(1, 2, 3))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out = args.out.with_suffix(".npz")
    np.savez_compressed(out, time_ns=np.arange(1, steps + 1) * dt_ns, initial_observed_nm=observed,
                        bead_positions_nm=frames, task_path=predicted, finite=finite)
    dump(args.out.with_suffix(".json"), {
        "task": task.name, "operator": task.operator, "pairs": task.pairs, "horizon_ns": task.horizon_ns,
        "history": selected.history, "observed_frames": required, "budget": args.budget, "beads": mapping.K,
        "mapping_hash": mapping.mapping_hash, "membership": mapping.membership,
        "protocol": args.protocol, "seed": args.seed, "samples": args.samples, "sample_dt_ns": dt_ns,
        "physical_condition": "ATLAS 300 K", "failed_paths": int((~finite).sum()),
        "checkpoint_sha256": sha256(args.checkpoint.read_bytes()).hexdigest(),
        "output_sha256": sha256(out.read_bytes()).hexdigest(),
        "initialization_seconds": initialize_seconds, "generation_seconds_including_burn_in": generate_seconds,
    })


if __name__ == "__main__":
    main()
