"""Refit shared ATLAS dynamics and selectors after the signed-dihedral correction."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

from scripts import v2_benchmark_task_coverage as coverage


CORRECTION = "0a391b1a613bb44824a3d8c6318773b2c64c971b"
BASE = Path("results/benchmark")
STEMS = dict(selector="projector_atlas_utility_sampling_v1", r3_registry="projector_atlas_r3_v1",
             protocol="atlas_multitask_protocol_v1", contact_reference="atlas_t04_volatility_projector_v1")
TARGET_ROLL = "atlas_t04_context_rolling_utility_v1"
OPERATOR = "prism/v2/operators.py"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("warm", "rolling"))
    parser.add_argument("--warm", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    if (args.warm == args.out) != (args.stage == "warm"):
        raise ValueError("the warm prefix equals out exactly when fitting the warm stage")
    corrected = subprocess.check_output(["git", "show", f"{CORRECTION}:{OPERATOR}"], cwd=coverage.ROOT)
    digest = sha256(corrected).hexdigest()
    if digest != coverage._digest(coverage.ROOT / OPERATOR):
        raise ValueError("the predeclared signed physical angle implementation changed")
    stage_module = ("scripts.v2_benchmark_atlas_multitask" if args.stage == "warm"
                    else "scripts.v2_benchmark_atlas_multitask_rolling")
    command = [sys.executable, "-m", stage_module, "--out", str(args.out), "--workers", str(args.workers)]
    for name, stem in STEMS.items():
        command.extend(["--" + name.replace("_", "-"), str(BASE/stem)])
    additional_parents = {}
    if args.stage == "rolling":
        import json
        warm_record = args.warm.with_suffix(".lineage.json")
        record = json.loads(warm_record.read_bytes())
        if record["stage"] != "warm" or record["physical_operator_sha256"] != digest:
            raise ValueError("rolling utility requires a new fit from corrected native torsions")
        additional_parents[str(warm_record)] = coverage._digest(warm_record)
        command.extend(["--source", str(args.warm), "--rolling", str(BASE/TARGET_ROLL)])
    lineage = dict(stage=args.stage, correction_commit=CORRECTION, physical_operator_sha256=digest,
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=coverage.ROOT, text=True).strip(),
        runner_sha256=coverage._digest(Path(__file__)), stage_source_sha256=coverage._digest(
            coverage.ROOT/(stage_module.replace(".", "/")+".py")), command=command,
        primary_source="native sampled Cartesian coordinates, static target atom binding and unchanged origin registry",
        forbidden="no archived T02 target values, circular energy scores, paths, dynamics coefficients or ranker weights reused",
        reused="historical membership and query/atom identities; only T04 event and T11 controls can use pre-correction scores",
        refit="all four physical transition groups and VAR21 on R1 for warm; rolling transfers existing T04-specific scalar fits into warm physical groups; both stages fit fresh fold-excluded shared, static and per-family utility rankers",
        additional_parents=additional_parents)
    coverage._write(args.out.with_suffix(".lineage.json"), lineage)
    subprocess.run(command, cwd=coverage.ROOT, check=True)


if __name__ == "__main__":
    main()
