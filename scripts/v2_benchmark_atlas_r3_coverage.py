"""Freeze a third-replica comparison for the existing ATLAS task registry."""

from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
import time
import tomllib
import traceback

from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_benchmark_task_coverage_v2 as existing
from scripts.v2_benchmark_atlas_context_sampling import load_checkpoint


TRACK = "validation_replica_3"


def third_replicas(atlas_root, cases, *, historical_tests):
    training = {c["system"]: c for c in cases if c["track"] == "train"}
    second = {c["system"]: c for c in cases if c["track"] == "validation_replica"}
    held = {c["cluster"] for c in cases if c["track"] == "validation_protein"}
    if not training or set(training) != set(second):
        raise ValueError("R3 must extend the existing paired training and R2 cohort")
    if any(c["cluster"] in historical_tests | held for c in training.values()):
        raise ValueError("R3 cohort intersects a historical test or unseen development cluster")
    added, seen = [], set()
    for system, first in training.items():
        other = second[system]
        if first["replica"] != 1 or other["replica"] != 2 or any(
            first[key] != other[key] for key in ("cluster", "seq_hash", "pdb_sha256", "pdb", "queries")
        ):
            raise ValueError(f"the two registered replicas have different tasks or topology for {system}")
        path = (atlas_root / first["pdb"]).with_name(f"{system}_prod_R3_fit.xtc")
        stat = path.stat()
        identity = stat.st_dev, stat.st_ino
        if not path.is_file() or not stat.st_size:
            raise ValueError(f"missing or empty third replica for {system}")
        if identity in seen or any(path.samefile(atlas_root / c["xtc"]) for c in (first, other)):
            raise ValueError(f"the third replica aliases an existing trajectory for {system}")
        seen.add(identity)
        added.append(dict(first, replica=3, track=TRACK, xtc=str(path.relative_to(atlas_root)),
                          xtc_stat={"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}))
    return added


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="already fitted 128-path utility archive")
    parser.add_argument("--out", type=Path, required=True, help="new protocol and coverage artifact prefix")
    args = parser.parse_args()
    protocol_path, coverage_path = (args.out.with_suffix(f".{ext}") for ext in ("config.json", "coverage.json"))
    if any(path.exists() for path in (protocol_path, coverage_path)):
        raise FileExistsError(args.out)
    parent, _, _, _, checkpoint = load_checkpoint(args.source)
    cohort, _, reference, parents = trial.load_inputs()
    trial.add_direct_comparator(reference, parents)
    if parent["parents"] != parents or parent.get("utility_sampling", {}).get("fitted_paths_per_seed") != 128:
        raise ValueError("third-replica confirmation needs the frozen 128-path selector and registered cohort")
    atlas_root = Path(tomllib.loads((coverage.ROOT / "configs/local.toml").read_text())["paths"]["atlas"])
    historical_tests = existing._historical_tests()
    cases = third_replicas(atlas_root, cohort["cases"], historical_tests=historical_tests)
    sources = ("scripts/v2_benchmark_atlas_r3_coverage.py", "scripts/v2_benchmark_atlas_context.py",
               "scripts/v2_benchmark_task_coverage.py", "scripts/v2_benchmark_task_coverage_v2.py",
               "scripts/v2_benchmark_atlas_context_sampling.py", "prism/v2/labels.py", "prism/v2/operators.py",
               "prism/v2/taskspec.py", "prism/data.py")
    protocol = dict(schema="prism-atlas-r3-projector-v1", code_commit=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip(), code_sha256={f: coverage._digest(coverage.ROOT / f) for f in sources},
        parents=parents, model_checkpoint=checkpoint, cases=cases,
        historical_split_sha256={name: coverage._digest(coverage.ROOT / name) for name in existing.HISTORICAL_SPLITS},
        track=TRACK, stride_ns=cohort["stride_ns"], coverage_gate=cohort["coverage_gate"],
        risk=cohort["risk"], event=cohort["event"], samples=parent["samples"], rollout_seeds=parent["rollout_seeds"],
        metric=parent["metric"], W_ns=parent["W_ns"], prediction_ns=parent["prediction_ns"],
        scope="same proteins as training R1 and reported R2; unique R3 files; no model fitting or threshold changes on R3",
        primary="T04 learned_rank minus task_swap using the frozen 128-path selector",
        secondary=["T04 learned_rank minus fixed_by_kind", "T04 learned_rank minus target-history VAR and direct HGB",
                   "T02 learned_rank minus task_swap, fixed_by_kind and target-history VAR"],
        clustering="equal protein and canonical sequence cluster weights, 5000 paired bootstraps",
        bootstrap_seed=parent["bootstrap_seed"])
    coverage._write(protocol_path, protocol)
    digest = coverage._digest(protocol_path)
    locked = json.loads(protocol_path.read_bytes())
    print(protocol_path, digest, flush=True)
    started = time.perf_counter()
    rows, failures = [], []
    for case in locked["cases"]:
        try:
            row = coverage._case_coverage(atlas_root, case, locked)
            existing.validate_reused_row(case, row)
            rows.append(row)
        except Exception:
            failures.append(dict(system=case["system"], error=traceback.format_exc()))
    result = dict(config_sha256=digest, rows=rows, failures=failures, observed_cases=len(rows),
                  coverage=coverage.summarize(rows, locked["coverage_gate"]), elapsed_s=time.perf_counter() - started)
    coverage._write(coverage_path, result)
    print(coverage_path, coverage._digest(coverage_path), f"{len(rows)} third replicas, {len(failures)} failures", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
