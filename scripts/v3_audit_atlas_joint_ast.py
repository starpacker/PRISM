"""Replay the registered ATLAS dual-site evaluator through the general Prediction AST."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from prism.v2 import atlas
from prism.v2.compound_rotamer import JointRotamerTask
from prism.v2.deployment import readout_paths
from prism.v2.labels import conjunction_initial_cores, label_future
from prism.v2.operators import execute
from prism.v2.taskspec import parse_task
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_evaluate_deployed_prism as deploy
from scripts import v2_train_region_proposer as base
from scripts.v2_benchmark_atlas_second_add import read_gzip
from scripts.v2_train_open_relational_projector import writez

LEGACY = Path("results/benchmark/atlas_compound_rotamer_v1/coverage.json.gz")
LEGACY_CONFIG = LEGACY.with_name("config.json")
DEST = LEGACY.parent.with_name("atlas_v3_joint_ast_v1")
CONFIG = DEST / "config.json"


def freeze():
    base.frozen()
    paths = (base.CONFIG, LEGACY_CONFIG, LEGACY, Path("scripts/v3_audit_atlas_joint_ast.py"),
             Path("prism/v2/taskspec.py"), Path("prism/v2/labels.py"), Path("prism/v2/deployment.py"),
             Path("prism/v2/compound_rotamer.py"))
    coverage._write(CONFIG, dict(
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        sources={str(path): base.file_hash(path) for path in paths},
        split="Frozen 120 ATLAS training R1 and 111 development trajectories; confirmation excluded",
        task="Existing T03 two-site AND; original native query, onset, dwell, risk set and 49 lead grid",
        layout_budget=dict(max_dim=2, max_history_ns=2., max_program_nodes=32),
        purpose="Deterministic old/new evaluator parity, including a truth-derived readout fixture. "
                "No model fitting or predictive score.",
    ))


def compile_joint(native, layout_budget):
    children = [{key: child[key] for key in ("id", "observable", "prediction")} for child in native]
    return parse_task(dict(id="T03_dual_site_AND", prediction=dict(type="and", children=children),
                           protocol=native[0]["protocol"], budget=layout_budget))


def measure(job):
    root, case, layout_budget = job
    started = perf_counter()
    original = [base.rotamer_dsl(query) for query in base.rotamer.native_queries(root, case)]
    scalar = tuple(parse_task(item) for item in original)
    legacy = JointRotamerTask(scalar)
    task = compile_joint(original, layout_budget)
    if len(task.leaves) != 2 or task.lead_count != 49:
        raise ValueError("unexpected compiled native T03 conjunction")
    if any(leaf.observable != old.observable or leaf.prediction != old.prediction or leaf.protocol != old.protocol
           for leaf, old in zip(task.leaves, scalar, strict=True)):
        raise ValueError("compiled leaf changed its registered scientific task")
    replica, stride = base.kernel.geometry(root, case)
    structure = atlas.build_structure(replica, np.arange(0, replica.n_frames, stride))
    series = np.stack([execute(leaf.observable, structure) for leaf in task.leaves])
    history, horizon = task.protocol.history_frames, task.horizon_frames
    all_rows = []
    for origin in coverage.window_origins(structure.n_frames, history, horizon):
        prefix = series[:, origin + 1 - history:origin + 1]
        cores = conjunction_initial_cores(task, prefix)
        lead = None
        checked_readout = False
        if cores is not None:
            truth = label_future(task, series, origin)
            lead = truth.event_frame - origin if truth.event else None
            future = series[:, origin + 1:origin + 1 + horizon]
            # These fixtures check algebraic equality of evaluator implementations only.
            fixtures = np.stack([future, np.roll(future, 4, axis=1),
                                 np.broadcast_to(prefix[:, -1:], future.shape)], axis=1)
            cdf = readout_paths(task, fixtures, initial_core=cores)["onset_cdf"]
            if not np.array_equal(cdf, legacy.forecast_cdf(prefix, fixtures)):
                raise ValueError("compiled paired readout differs from frozen native implementation")
            checked_readout = True
        all_rows.append(dict(origin=origin, eligible=cores is not None, lead=lead, paired_readout=checked_readout))
    if coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("registered trajectory changed during replay")
    source = {key: case[key] for key in ("system", "cluster", "track", "replica")}
    return dict(**source, task_sha256=task.hash, task_hashes=[item.hash for item in scalar],
                site_queries=[item.id for item in scalar], rows=all_rows, elapsed_seconds=perf_counter() - started)


def replay(workers):
    frozen = base.read(CONFIG)
    if any(base.file_hash(Path(path)) != hashed for path, hashed in frozen["sources"].items()):
        raise ValueError("registered AST audit sources changed")
    cohort = base.frozen()
    archive = {(row["system"], row["replica"]): row for row in read_gzip(LEGACY)}
    cases = cohort["train"] + cohort["development"]
    if set(archive) != {(row["system"], row["replica"]) for row in cases} or len(cases) != 231:
        raise ValueError("unexpected native conjunction cohort")
    root = deploy.source_root()
    jobs = ((root, case, frozen["layout_budget"]) for case in cases)
    started = perf_counter()
    checked, counts = [], defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(measure, jobs):
            legacy = archive[result["system"], result["replica"]]
            if (result["task_hashes"] != legacy["task_hashes"] or result["site_queries"] != legacy["site_queries"]
                    or [{key: value for key, value in row.items() if key != "paired_readout"}
                        for row in result["rows"]] != legacy["rows"]):
                raise ValueError(f"compiled risk set or onset mismatch for {result['system']} R{result['replica']}")
            checked.append(result)
            counts[result["track"]].update(trajectories=1, origins=len(result["rows"]),
                eligible=sum(row["eligible"] for row in result["rows"]),
                positive=sum(row["lead"] is not None for row in result["rows"]),
                readout_parity=sum(row["paired_readout"] for row in result["rows"]))
    output = DEST / "replay.json.gz"
    if output.exists():
        raise FileExistsError(output)
    writez(output, checked)
    coverage._write(DEST / "summary.json", dict(
        config_sha256=base.file_hash(CONFIG), replay_sha256=base.file_hash(output),
        by_role={role: dict(count) for role, count in counts.items()},
        wall_seconds=perf_counter() - started,
        worker_seconds=sum(row["elapsed_seconds"] for row in checked), failures=[],
    ))
    print(dict(counts), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "replay"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        replay(args.workers)
