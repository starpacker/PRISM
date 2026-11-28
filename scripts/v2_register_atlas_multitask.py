"""Register matched local and global ATLAS queries before fitting any model."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib
import traceback

import numpy as np

from prism.v2.benchmark import benchmark_case
from prism.v2.operators import execute
from prism.v2.query_projector import project_query
from scripts import v2_benchmark_atlas_context as context
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_benchmark_atlas_context_sampling import load_checkpoint
from scripts.v2_benchmark_atlas_r3_scores import load_registry
from scripts.v2_replay_benchmark import task_for


FAMILIES = ("T02", "T04", "T11")
QUERY_SEED = 20261216
LEGACY_ID = "atlas-t11-expanded-dev"
LEGACY_CONFIG = "results/benchmark/replay_v1.config.json"
LEGACY_CONFIG_HASH = "7b3775ee9faeaca8ff9df062bd707029daa64ec11ec10a1ce24b02e93546813a"
KEYS = context.extension.KEY_FIELDS


def matched_tasks(case, local, origin, global_id):
    """Assign one of each eligible local query using membership and stable identities only."""
    by_family = {"T02": [], "T04": []}
    for query in local:
        family = query["family"]
        starts = query["eligible_starts"] if family == "T02" else [row["start"] for row in query["risk_windows"]]
        if origin in starts:
            by_family[family].append(query["task_id"])
    if not all(by_family.values()):
        return None
    chosen = {"T11": global_id}
    for family, names in by_family.items():
        token = f"{QUERY_SEED}:{case['system']}:{origin}:{family}".encode()
        chosen[family] = sorted(names)[int.from_bytes(sha256(token).digest()[:8], "little") % len(names)]
    return chosen


def frozen_inputs(selector, r3_registry):
    _, _, _, _, checkpoint = load_checkpoint(selector)
    r3, r3_labels, registry = load_registry(r3_registry, checkpoint)
    cohort, archive, _, parents = context.load_inputs()
    path = coverage.ROOT / LEGACY_CONFIG
    if coverage._digest(path) != LEGACY_CONFIG_HASH:
        raise ValueError("the unified T11 legacy protocol changed")
    protocol = json.loads(path.read_bytes())["protocols"][LEGACY_ID]
    for name, digest in protocol["sources"].items():
        if coverage._digest(coverage.ROOT / name) != digest:
            raise ValueError(f"frozen T11 provenance changed: {name}")
    previous_development = {(row["system"], row["replica"], row["cluster"])
                            for row in protocol["tracks"]["validation_unseen"]["replicas"]}
    admitted, excluded = [], []
    for case, labels in zip(cohort["cases"] + r3["cases"], archive["rows"] + r3_labels["rows"], strict=True):
        system = case["system"], case["replica"], case["cluster"]
        if case["track"] == "validation_protein" and system not in previous_development:
            excluded.append({field: case[field] for field in KEYS})
        else:
            admitted.append((case, labels))
    if {tuple(case[k] for k in ("system", "replica", "cluster")) for case, _ in admitted
            if case["track"] == "validation_protein"} != previous_development:
        raise ValueError("historical unseen T11 sources are not a subset of the frozen local benchmark")
    folds = context.fold_assignment([case for case, _ in admitted if case["track"] == "train"],
                                    folds=context.FOLDS, seed=context.FOLD_SEED)
    return admitted, excluded, protocol, folds, parents | registry | checkpoint | protocol["sources"] | {LEGACY_CONFIG: LEGACY_CONFIG_HASH}


def legacy_truth(protocol):
    source = json.loads((coverage.ROOT / protocol["raw_path"]).read_bytes())
    if source["failures"]:
        raise ValueError("the historical T11 reference has failed scores")
    results = defaultdict(lambda: defaultdict(dict))
    for row in source["rows"]:
        if row["arm"] not in {"persistence", "target_history"}:
            continue
        bank = results[row["system"]][row["start"]]
        truth = np.asarray(row["truth"], dtype=bool)
        if len(truth) != protocol["metric"]["lead_count"]:
            raise ValueError("historical T11 CDF length changed")
        hit = np.flatnonzero(truth)
        if row["arm"] == "persistence":
            bank["event_lead"] = int(hit[0]) + 1 if len(hit) else None
            bank["persistence"] = float(truth.mean())
        else:
            bank.setdefault("target_history", {})[row["seed"]] = float(np.mean((np.asarray(row["cdf"]) - truth)**2))
    for origins in results.values():
        for entry in origins.values():
            scores = entry.pop("target_history")
            if "event_lead" not in entry or set(scores) != set(protocol["seeds"]):
                raise ValueError("incomplete historical T11 reference")
            entry["legacy_var21"] = float(np.mean(list(scores.values())))
    return dict(results)


def register_case(args):
    atlas_root, case, local, protocol, historical = args
    start = perf_counter()
    ref, observed = context.load_case_geometry(atlas_root, case, local)
    n_alpha = int(np.count_nonzero(ref.atom_name == "CA"))
    task = task_for(protocol, 0, n_alpha, 300)
    bound = project_query(task, ref)
    values = execute(task.observable, observed)
    grid = protocol["window_grid"]
    origins = range(grid["first_end_frame"], len(values) - task.horizon_frames, grid["spacing_frames"])
    risk = []
    for origin in origins:
        window = benchmark_case(task, values, origin)
        if window is None:
            continue
        event = window.label.event_frame - origin if window.label.event else None
        fields = dict(origin=origin, event_lead=event, tasks=matched_tasks(case, local["queries"], origin, task.id))
        if historical is not None:
            old = historical[origin]
            if event != old["event_lead"]:
                raise ValueError(f"native T11 onset differs from historical reference at {case['system']} {origin}")
            fields.update(legacy_var21=old["legacy_var21"], legacy_persistence=old["persistence"])
        risk.append(fields)
    if historical is not None and set(historical) != {r["origin"] for r in risk}:
        raise ValueError(f"native T11 risk set changed for {case['system']}")
    return dict(record={key: case[key] for key in KEYS}, sampled_frames=observed.n_frames,
                task_sha256=task.hash, target_binding_sha256=bound.binding_hash, n_ca=n_alpha,
                target_atoms=len(bound.atom_indices), threshold_nm=task.prediction.threshold,
                candidate_origins=len(origins), risk=risk, project_and_label_s=perf_counter()-start)


def coverage_by_role(rows):
    stats = defaultdict(Counter)
    for row in rows:
        s = stats[row["record"]["track"]]
        shared = [w for w in row["risk"] if w["tasks"]]
        events = sum(w["event_lead"] is not None for w in shared)
        s.update(trajectories=1, candidate_origins=row["candidate_origins"], t11_risk=len(row["risk"]),
                 t11_risk_with_events=sum(w["event_lead"] is not None for w in row["risk"]),
                 common_origins=len(shared), common_events=events, common_trajectories=bool(shared),
                 common_event_trajectories=bool(events))
    return {track: dict(counts) for track, counts in stats.items()}


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("selector", "r3-registry", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    args = parser.parse_args()
    config, raw, failure = (args.out.with_suffix(f".{ext}.json") for ext in ("config", "coverage", "failure"))
    if any(p.exists() for p in (config, raw, failure)):
        raise FileExistsError(args.out)
    cases, excluded, protocol, folds, parents = frozen_inputs(args.selector, args.r3_registry)
    files = ("scripts/v2_register_atlas_multitask.py", "scripts/v2_benchmark_atlas_context.py",
             "scripts/v2_replay_benchmark.py", "prism/v2/benchmark.py", "prism/v2/labels.py", "prism/v2/operators.py",
             "prism/v2/query_projector.py")
    coverage._write(config, dict(schema="prism-atlas-matched-task-protocol-v1", parents=parents,
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        code_sha256={name: coverage._digest(coverage.ROOT / name) for name in files}, training_cluster_folds=folds,
        local_metrics={"T02": "circular energy", "T04": "5 ns registered event Brier"}, t11_protocol=protocol,
        query_seed=QUERY_SEED, selection="one eligible query per family from the registered risk membership", workers=args.workers,
        cases=[{key: case[key] for key in (*KEYS, "xtc", "xtc_stat", "pdb_sha256")} for case, _ in cases], excluded=excluded))
    digest = coverage._digest(config)
    print(config, digest, flush=True)
    start = perf_counter()
    atlas_root = Path(tomllib.loads((coverage.ROOT / "configs/local.toml").read_text())["paths"]["atlas"])
    try:
        historical = legacy_truth(protocol)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(register_case, ((atlas_root, case, labels, protocol,
                         historical.get(case["system"], {}) if case["track"] == "validation_protein" else None)
                        for case, labels in cases)))
        stats = coverage_by_role(rows)
        unseen = stats["validation_protein"]
        if (unseen["common_origins"], unseen["common_events"], unseen["common_trajectories"]) != (496, 36, 40):
            raise ValueError("the frozen unseen T11 benchmark no longer matches the common-window join")
        coverage._write(raw, dict(config_sha256=digest, failures=[], rows=rows, coverage=stats,
                                  elapsed_s=perf_counter()-start))
    except Exception:
        coverage._write(failure, dict(config_sha256=digest, error=traceback.format_exc(), elapsed_s=perf_counter()-start))
        raise
    print(raw, coverage._digest(raw), stats, flush=True)


if __name__ == "__main__":
    main()
