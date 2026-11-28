"""Score the one-member T01 persistence reference on linked FastFolding windows."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.v2_fastfolding_clock_link import OUT, _check_file_records, _record, _save
from scripts.v2_fastfolding_linked_distance import STEM


def persistence_crps(observed, future):
    """One-member empirical CRPS for each query on a shared time window."""
    observed, future = np.asarray(observed, dtype=float), np.asarray(future, dtype=float)
    if (observed.ndim != 2 or future.ndim != 2 or observed.shape[1] != future.shape[1]
            or not observed.size or not future.size or not np.isfinite(observed).all()
            or not np.isfinite(future).all()):
        raise ValueError("Invalid observed or future T01 window")
    return np.abs(future - observed[-1]).mean(axis=0)


def _by_case(rows):
    cases = {row["case_id"]: row for row in rows}
    if len(cases) != len(rows):
        raise ValueError("Duplicate FastFolding case identity")
    return cases


def score(coverage_path, out):
    start = perf_counter()
    coverage = json.loads(coverage_path.read_text())
    _check_file_records([coverage[name] for name in ("prefix", "truth", "config")])
    prefixes, references, config = (json.loads(Path(coverage[name]["path"]).read_text())
                                    for name in ("prefix", "truth", "config"))
    if any(pack["config"] != coverage["config"] or pack["unit"] != "nm"
           for pack in (prefixes, references)):
        raise ValueError("Prefix or truth does not match the frozen T01 coverage")
    stride = config["step_ps"]
    if (
        prefixes["relative_times_ps"] != list(range(-config["observation_ns"] * 1000, stride, stride))
        or references["relative_times_ps"] != list(range(stride, config["forecast_ns"] * 1000 + stride, stride))
    ):
        raise ValueError("FastFolding persistence inputs disagree on the physical time grid")
    prefix, truth = _by_case(prefixes["rows"]), _by_case(references["rows"])
    valid = _by_case([row for row in coverage["windows"] if not row["failures"]])
    if not valid or set(valid) != set(prefix) or set(valid) != set(truth):
        raise ValueError("FastFolding persistence cases do not match accepted windows")
    scores = []
    by_source = defaultdict(list)
    for key, coverage_row in valid.items():
        x, y = prefix[key]["observed_nm"], truth[key]["future_nm"]
        if (len(x) != len(prefixes["relative_times_ps"])
                or len(y) != len(references["relative_times_ps"])):
            raise ValueError(f"Score row disagrees with the frozen lead count: {key}")
        loss = persistence_crps(x, y)
        run = coverage_row["run_directory_name"]
        by_source[run].append(loss)
        scores.append({"case_id": key, "run_directory_name": run, "crps_nm_by_target": loss.tolist()})
    summary = {run: {"windows": len(vals), "crps_nm_by_target": np.mean(vals, axis=0).tolist(),
                     "mean_crps_nm": float(np.mean(vals))}
               for run, vals in sorted(by_source.items())}
    outdoc = {
        "reference": "repeat last observed target distance for each forecast step",
        "metric": "time-averaged one-member empirical CRPS in nm",
        "scope": "development-only reference; run groups are not assumed independent replicas",
        "observation_ns": config["observation_ns"],
        "forecast_ns": config["forecast_ns"],
        "stride_ps": stride,
        "candidate_windows": coverage["candidate_windows"],
        "scored_windows": len(valid),
        "excluded_case_ids": [row["case_id"] for row in coverage["windows"] if row["failures"]],
        "per_source_directory": summary,
        "equal_source_mean_crps_nm": float(np.mean([row["mean_crps_nm"] for row in summary.values()])),
        "window_scores": scores,
        "inputs": {**{name: coverage[name] for name in ("prefix", "truth", "config")},
                   "coverage": _record(coverage_path)},
        "score_source": _record(Path(__file__).resolve()),
        "elapsed_s": perf_counter() - start,
    }
    _save(out, outdoc)
    print(f"{len(valid)} windows, equal-source mean CRPS {outdoc['equal_source_mean_crps_nm']:.6f} nm")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage", type=Path, default=OUT / f"{STEM}.json")
    parser.add_argument("--out", type=Path, default=OUT / f"{STEM}.persistence.json")
    args = parser.parse_args()
    score(args.coverage, args.out)


if __name__ == "__main__":
    main()
