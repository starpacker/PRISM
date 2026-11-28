"""Replay trained v3 first actions for A, B and A AND B on the same ATLAS prefix."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import subprocess
from time import perf_counter

import mdtraj as md
import numpy as np
import torch

from prism.v2.atlas import build_structure
from prism.v2.taskspec import parse_task
from prism.v3.alignment import propose_alignment
from prism.v3.alignment_inputs import build_alignment_suite
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_train_region_proposer as base
from scripts import v3_atlas_alignment as alignment
from scripts import v3_audit_atlas_joint_ast as audit
from scripts.v2_train_open_relational_projector import writez

DEST = alignment.DEST.with_name("atlas_v3_alignment_and_v1")
CONFIG = DEST / "config.json"


def freeze():
    cfg = alignment.frozen()
    fit = alignment.read_json(alignment.DEST / "fit.json")
    if fit["config_sha256"] != base.file_hash(alignment.CONFIG):
        raise ValueError("alignment checkpoint does not belong to the registered model")
    sources = [Path("scripts/v3_replay_atlas_alignment_and.py"), alignment.CONFIG, audit.CONFIG, base.CONFIG,
               alignment.DEST / "fit.json", *(alignment.DEST / f"{name}.pt" for name in cfg["arms"])]
    coverage._write(CONFIG, dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        sources={str(p): base.file_hash(p) for p in sources}, observed_frames=21, retained_frames=3,
        task_variants=["A", "B", "A AND B"], checkpoint_training="120 R1, scalar tasks only",
        comparison="Same 2 ns native prefix and same fixed candidate bank. Normalize layout budget "
                   "across the three queries. Record one legal executable hard action per query. "
                   "No compound utility, dynamics, or held outcomes are used.",
        scope="Same-prefix compound conditioning diagnostic on the existing 111 development trajectories.",
    ))


def initialize(cfg):
    global MODELS, CONFIGURATION
    torch.set_num_threads(1)
    MODELS = {}
    CONFIGURATION = cfg
    state = alignment.read_json(alignment.DEST / "fit.json")
    for mode in cfg["arms"]:
        path = alignment.DEST / f"{mode}.pt"
        if base.file_hash(path) != state["checkpoints"][mode]:
            raise ValueError("wrong trained alignment model")
        model = alignment.create_model(cfg, mode)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        MODELS[mode] = model.eval()


def run_case(job):
    case, case_info, layout_budget = job
    started = perf_counter()
    rep, stride = alignment.geometry(alignment.local_root(), case)
    observed = build_structure(rep, np.arange(case_info["observed_frames"]) * stride)
    reference = replace(observed, xyz_nm=md.load_pdb(str(rep.topology)).xyz.astype(float))
    native = [base.rotamer_dsl(q) for q in base.rotamer.native_queries(alignment.local_root(), case)]
    joint = audit.compile_joint(native, layout_budget)
    singles = tuple(parse_task(dict(spec, budget=layout_budget)) for spec in native)
    tasks = (*singles, joint)
    inputs = build_alignment_suite(tasks, reference, observed,
        neighbors=CONFIGURATION["model"]["neighbors"], retained_frames=case_info["retained_frames"])
    named_regions = [{(str(reference.chain_id[i]), int(reference.residue_index[i]))
                      for group in item.task_operand_indices for i in group} for item in inputs[:2]]
    result = {}
    for mode, model in MODELS.items():
        records = []
        for task, item in zip(tasks, inputs, strict=True):
            pick, = propose_alignment(model, item)
            projected = pick.mapping.project(observed)
            if projected.shape != (observed.n_frames, 1) or not np.isfinite(projected).all():
                raise ValueError("chosen hard action did not execute on the legal physical prefix")
            if not task.budget.allows(pick.mapping, (case_info["retained_frames"] - 1) * task.protocol.stride_ns):
                raise ValueError("selected hard action is over budget")
            selected_residues = {(chain, residue) for group in pick.operand_atoms for chain, residue, _ in group}
            records.append(dict(task_sha256=task.hash, program=pick.mapping.variables[0].node.op,
                mapping_sha256=pick.mapping.hash, binding_sha256=pick.binding_sha256, atoms=pick.operand_atoms,
                score=pick.score, anchor_overlap=[bool(selected_residues & anchor) for anchor in named_regions]))
        result[mode] = records
    return dict(**{k: case[k] for k in ("system", "cluster", "track", "replica")},
                elapsed_seconds=perf_counter() - started, actions=result)


def replay(workers):
    case_info = base.read(CONFIG)
    if any(base.file_hash(Path(name)) != expected for name, expected in case_info["sources"].items()):
        raise ValueError("registered composite replay inputs changed")
    cfg = alignment.frozen()
    bank = base.frozen()["development"]
    layout_budget = base.read(audit.CONFIG)["layout_budget"]
    jobs = ((case, case_info, layout_budget) for case in bank)
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(cfg,)) as pool:
        rows = list(pool.map(run_case, jobs))
    stats = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        for mode, (a, b, joint) in row["actions"].items():
            maps = a["mapping_sha256"], b["mapping_sha256"], joint["mapping_sha256"]
            stats[row["track"]][mode].update(
                cases=1, a_b_switch=maps[0] != maps[1], joint_distinct_from_both=maps[2] not in maps[:2],
                a_anchor=a["anchor_overlap"][0], b_anchor=b["anchor_overlap"][1],
                joint_both_anchors=all(joint["anchor_overlap"]),
            )
    path = DEST / "choices.json.gz"
    if path.exists():
        raise FileExistsError(path)
    writez(path, rows)
    summary = {track: {mode: dict(values) for mode, values in arms.items()} for track, arms in stats.items()}
    coverage._write(DEST / "summary.json", dict(config_sha256=base.file_hash(CONFIG),
        choices_sha256=base.file_hash(path), by_track=summary, wall_seconds=perf_counter() - started,
        worker_seconds=sum(row["elapsed_seconds"] for row in rows), failures=[]))
    print(summary, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "replay"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        replay(args.workers)
