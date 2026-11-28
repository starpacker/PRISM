"""Verify typed query operand acquisition on frozen ATLAS development prefixes."""

import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter
import tomllib

import numpy as np

from prism import data
from prism.v2 import atlas
from prism.v2.operators import execute
from prism.v2.query_projector import project_query
from prism.v2.taskspec import parse_task
from prism.v2.version import code_version
from scripts import v2_benchmark_atlas_controls as controls
from scripts.v2_replay_benchmark import ROOT


def inspect_prefix(record, root, config):
    pdb = root / record["pdb"]
    xtc = root / record["xtc"]
    if controls.coverage._digest(pdb) != record["pdb_sha256"] or controls.coverage._tag(xtc) != record["xtc_stat"]:
        raise ValueError("source differs from the frozen task registration")
    replica = data.inspect_atlas(pdb, record["replica"])
    stride = config["stride_ns"] / replica.dt_ns
    if round(stride) < 1 or not np.isclose(stride, round(stride), atol=1e-8, rtol=0):
        raise ValueError("source clock differs from frozen task registration")
    prefix_end = round(config["history_ns"] / config["stride_ns"])
    structure = atlas.build_structure(replica, np.arange(prefix_end + 1) * round(stride))
    rows, supports = [], []
    for query in record["queries"]:
        task = parse_task(query["task"])
        result = project_query(task, structure)
        expected = set(query["atom_indices"])
        actual = set(map(int, result.atom_indices))
        ref = execute(task.observable, structure)
        delta = float(np.max(np.abs(result.values[:, 0] - ref)))
        rows.append(dict(task=task.id, family=query["family"], kind=query["kind"],
                         mapping_hash=result.mapping_hash, binding_hash=result.binding_hash,
                         expected=sorted(expected), selected=sorted(actual),
                         support_exact=actual == expected, observable_max_abs_error=delta,
                         stored_scalar_count=result.stored_scalar_count,
                         required_coordinate_scalars=result.required_coordinate_scalars,
                         supplied_coordinate_scalars=result.supplied_coordinate_scalars))
        supports.append((expected, actual))
    pairs = list(combinations(supports, 2))
    differing = [(left[1], right[1]) for left, right in pairs if left[0] != right[0]]
    same = [(left[1], right[1]) for left, right in pairs if left[0] == right[0]]
    return dict(track=record["track"], system=record["system"], replica=record["replica"],
                origin_grid_frame=prefix_end, prefix_frames=prefix_end + 1, queries=rows,
                task_swaps=dict(distinct_expected=len(differing), distinct_selected=sum(a != b for a, b in differing),
                                same_expected=len(same), same_selected=sum(a == b for a, b in same)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    config_raw = controls.FROZEN_CONFIG.read_bytes()
    if sha256(config_raw).hexdigest() != controls.FROZEN_CONFIG_HASH:
        raise ValueError("frozen ATLAS query registration changed")
    config = json.loads(config_raw)
    atlas_root = Path(tomllib.loads((ROOT / "configs/local.toml").read_text())["paths"]["atlas"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sources = ("prism/v2/query_projector.py", "prism/v2/operators.py", "prism/v2/taskspec.py",
               "prism/v2/atlas.py", "prism/data.py", "scripts/v2_benchmark_task_coverage.py",
               "scripts/v2_audit_query_support.py")
    freeze = dict(source_sha256=controls.FROZEN_CONFIG_HASH, policy="exact typed observable projection",
                  code=code_version(),
                  source_code_sha256={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in sources},
                  tracks=sorted(controls.TRACKS), prefix="first full licensed observed window on frozen clock",
                  metric="exact registered support and static empirical readout parity; no future labels")
    with args.out.with_suffix(".config.json").open("x") as stream:
        json.dump(freeze, stream, indent=2)
    started = perf_counter()
    cases, failures = [], []
    totals = defaultdict(lambda: dict(queries=0, exact=0, max_observable_error=0.0))
    for record in config["cases"]:
        if record["track"] not in controls.TRACKS:
            raise ValueError("unexpected track in frozen development cohort")
        try:
            case = inspect_prefix(record, atlas_root, config)
            cases.append(case)
            for row in case["queries"]:
                group = totals[record["track"], row["family"]]
                group["queries"] += 1
                group["exact"] += int(row["support_exact"])
                group["max_observable_error"] = max(group["max_observable_error"], row["observable_max_abs_error"])
        except (OSError, ValueError, RuntimeError) as exc:
            failures.append(dict(system=record["system"], track=record["track"],
                                 error=type(exc).__name__, message=str(exc)))
    config_sha = sha256(args.out.with_suffix(".config.json").read_bytes()).hexdigest()
    report = dict(config_sha256=config_sha, code=freeze["code"], cases=cases, failures=failures,
                  jobs=len(config["cases"]), elapsed_seconds=perf_counter() - started,
                  summary={":".join(key): val for key, val in totals.items()})
    with args.out.open("x") as stream:
        json.dump(report, stream, allow_nan=False, separators=(",", ":"))
    print(report["summary"], flush=True)
    if (failures or any(x["queries"] != x["exact"] or x["max_observable_error"] > 1e-10 for x in totals.values())):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
