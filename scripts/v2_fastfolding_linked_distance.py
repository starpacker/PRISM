"""Freeze and audit native FastFolding T01 windows with separated prefix and truth files."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from prism.v2.fastfolding_audit import _pdb_atom_keys, file_sha256
from scripts.v2_fastfolding_clock_link import (
    CLOCK, OUT, ROOT, _check_file_records, _record, _save, _verify_window,
)


STEM = "fastfolding_t01_linked_native_v1"
PILOT = ROOT / "results/v2/p2/atlas_t01_pilot_config.json"
PILOT_SHA256 = "228575234c6ba05634082515a47d7b06a3ca2c95401a9a8ca5bf65d574c801b2"
RAW = Path("/liuyutian/folddata/FastFolding")
RUNS = (
    ("1FME", "1FME-1-protein", "BBA_325K_102ms", [24713, 340939]),
    ("UVF", "UVF-0-protein", "Homeodomain_360K_129ms", [24713, 403959]),
    ("UVF", "UVF-1-protein", "Homeodomain_360K_198ms", [61287, 919089]),
)


def _pairs(n_ca, fractions):
    return [tuple((n_ca - 1) * numerator // denominator for numerator, denominator in pair)
            for pair in fractions]


def partition_distances(xyz_angstrom, ca_indices, fractions, history_frames, future_frames):
    if len(xyz_angstrom) != history_frames + future_frames:
        raise ValueError("Coordinate frame count differs from the frozen history and forecast")
    pairs = _pairs(len(ca_indices), fractions)
    if not pairs or any(not 0 <= left < right < len(ca_indices) for left, right in pairs):
        raise ValueError("T01 fractions must resolve to distinct ordered C-alpha positions")
    i, j = np.asarray(ca_indices)[np.asarray(pairs)].T

    def project(positions):
        return np.linalg.norm(positions[:, i] - positions[:, j], axis=-1) / 10.0

    return project(xyz_angstrom[:history_frames]), project(xyz_angstrom[history_frames:])


def freeze(path):
    pilot_record = _record(PILOT)
    if pilot_record["sha256"] != PILOT_SHA256:
        raise ValueError("Historical T01 position rule source changed")
    protocol = json.loads(PILOT.read_text())
    cfg = {
        "schema": "prism-fastfolding-t01-linked-native-v1",
        "scope": "development coverage only, no model evaluated",
        "source_clock": "time-stamped NumPy feature export; raw frame identities verified per frame",
        "independent_replica_claim": False,
        "clock_directory": str(CLOCK),
        "step_ps": 200,
        "first_time_ps": 200,
        "index_offset": 10000,
        "observation_ns": 2,
        "forecast_ns": 16,
        "max_ca_pair_distance_error_angstrom": .005,
        "position_rule_source": pilot_record,
        "position_rule": protocol["target_selection"],
        "target_pair_fractions": protocol["target_pair_fractions"],
        "rigid_geometry": "direct Euclidean C-alpha distance in nm",
        "metric_for_future_models": "time-averaged empirical CRPS in nm",
        "selection": "two of the geometry-matched clock anchors per candidate; frozen before extracting T01 labels",
        "runs": [{
            "protein_group": protein, "run_directory_name": run,
            "raw_directory": str(RAW / run), "clock_aliases": [clock],
            "candidate_first_frames": anchors,
            "raw_reference_pdb": _record(RAW / run / f"{run}_ref.pdb"),
        } for protein, run, clock, anchors in RUNS],
        "source_code": [_record(p) for p in (
            Path(__file__).resolve(), ROOT / "scripts/v2_fastfolding_clock_link.py",
            ROOT / "prism/v2/fastfolding_clock_link.py", ROOT / "prism/v2/fastfolding_audit.py",
        )],
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                               text=True).strip(),
    }
    _save(path, cfg)


def audit(config_path, out_dir):
    start = perf_counter()
    cfg = json.loads(config_path.read_text())
    config = _record(config_path)
    _check_file_records(cfg["source_code"] + [cfg["position_rule_source"]]
                        + [run["raw_reference_pdb"] for run in cfg["runs"]])
    stride = cfg["step_ps"]
    if any(1000 * cfg[key] % stride for key in ("observation_ns", "forecast_ns")):
        raise ValueError("Frozen duration cannot be expressed on the saved grid")
    history = 1 + 1000 * cfg["observation_ns"] // stride
    future = 1000 * cfg["forecast_ns"] // stride
    fractions = cfg["target_pair_fractions"]
    jobs = [(run, first) for run in cfg["runs"] for first in run["candidate_first_frames"]]

    def verify(job):
        run, first = job
        reference = Path(run["raw_reference_pdb"]["path"]).read_bytes()
        row, xyz = _verify_window(first, cfg | run, reference)
        row["run_directory_name"] = run["run_directory_name"]
        row["protein_group"] = run["protein_group"]
        row["case_id"] = f"T01/{STEM}/{run['run_directory_name']}/{row['origin_frame']}"
        if xyz is None:
            return row, None, None
        keys = _pdb_atom_keys(reference)
        ca = [i for i, key in enumerate(keys) if key[2] == b"CA"]
        endpoints = [dict(chain=keys[i][0][:1].decode("ascii"),
                          author_residue=keys[i][0][1:].decode("ascii").strip(), atom="CA") for i in ca]
        tasks = [{"target": task, "ca_order_indices": [left, right],
                  "endpoints": [endpoints[left], endpoints[right]]}
                 for task, (left, right) in enumerate(_pairs(len(ca), fractions))]
        prefix, truth = partition_distances(xyz, ca, fractions, history, future)
        return row, {
            "case_id": row["case_id"], "origin_time_ps": row["origin_time_ps"],
            "tasks": tasks, "observed_nm": prefix.tolist(),
        }, {"case_id": row["case_id"], "future_nm": truth.tolist()}

    coverage, prefixes, truth = [], [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for row, prefix, target in pool.map(verify, jobs):
            coverage.append(row)
            print(f"{row['case_id']}: {row['verified_frames']}/{history + future} frames", flush=True)
            if prefix is not None:
                prefixes.append(prefix)
                truth.append(target)
    prefix_path = out_dir / f"{STEM}.prefix.json"
    truth_path = out_dir / f"{STEM}.truth.json"
    _save(prefix_path, {
        "schema": cfg["schema"], "config": config, "unit": "nm",
        "relative_times_ps": list(range(-(history - 1) * stride, stride, stride)),
        "rows": prefixes,
    })
    _save(truth_path, {
        "schema": cfg["schema"], "config": config, "unit": "nm",
        "relative_times_ps": list(range(stride, (future + 1) * stride, stride)),
        "rows": truth,
    })
    valid = [row for row in coverage if not row["failures"]]
    result_path = out_dir / f"{STEM}.json"
    _save(result_path, {
        "schema": cfg["schema"],
        "config": config,
        "scope": cfg["scope"],
        "candidate_windows": len(coverage),
        "verified_windows": len(valid),
        "verified_windows_by_source_directory": dict(Counter(r["run_directory_name"] for r in valid)),
        "verified_frames": sum(row["verified_frames"] for row in valid),
        "declared_source_directories": len(cfg["runs"]),
        "protein_groups_with_verified_windows": len({r["protein_group"] for r in valid}),
        "independent_replica_claim": False,
        "prefix": _record(prefix_path),
        "truth": _record(truth_path),
        "windows": coverage,
        "elapsed_s": perf_counter() - start,
    })
    print(f"{result_path}: {len(valid)}/{len(coverage)} complete windows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "audit"))
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    config = args.out_dir / f"{STEM}.config.json"
    if args.action == "freeze":
        freeze(config)
    else:
        audit(config, args.out_dir)


if __name__ == "__main__":
    main()
