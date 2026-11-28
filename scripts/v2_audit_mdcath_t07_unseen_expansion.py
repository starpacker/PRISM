"""Recheck the expansion using native DSSP residue counts and saved predictions."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from time import perf_counter
import tomllib

import h5py
import numpy as np

from scripts import v2_mdcath_t07_unseen_expansion as run


def read_gzip(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    config, summary = (json.loads(args.run.with_suffix(ext).read_bytes()) for ext in (".config.json", ".summary.json"))
    for key, ext in (("config", ".config.json"), ("coverage", ".coverage.json"), ("prefix", ".prefix.json.gz"),
                     ("forecast", ".forecast.json.gz"), ("raw", ".raw.json.gz"), ("replay", ".replay.json")):
        if summary[f"{key}_sha256"] != run.coverage._digest(args.run.with_suffix(ext)):
            raise ValueError(f"archive fingerprint mismatch for {key}")
    forecasts = {tuple(row["window"]):row["probabilities"] for row in read_gzip(args.run.with_suffix(".forecast.json.gz"))}
    prefixes = {run.volatility.window_identity(r):r["history"] for r in read_gzip(args.run.with_suffix(".prefix.json.gz"))}
    scores = read_gzip(args.run.with_suffix(".raw.json.gz"))
    scored = {run.volatility.window_identity(row):row for row in scores}
    if len(scored) != len(scores) or forecasts.keys() != prefixes.keys() or forecasts.keys() != scored.keys():
        raise ValueError("serialized prefixes, forecasts and scores use different windows")
    root = Path(tomllib.loads((run.coverage.ROOT / "configs/local.toml").read_text())["paths"]["mdcath"])
    h = config["horizon_ns"] // config["stride_ns"]
    if (h, config["history_ns"], config["stride_ns"], config["label"]["dwell_frames"],
            config["label"]["threshold"]) != (16, 2, 1, 3, .25):
        raise ValueError("audit expects the fixed T07 protocol")
    started, checks = perf_counter(), Counter()
    protein_errors = defaultdict(list)
    max_prefix_delta = max_score_delta = 0.
    for case in config["domains"]:
        with h5py.File(root/case["file"], "r") as file:
            for temp in config["temperatures"]:
                native = file[case["system"]][str(temp)][str(run.REPLICA)]["dssp"][:config["max_frames"]]
                checks["native_trajectories"] += 1
                for query in case["queries"]:
                    if query["heldout_query"]:
                        continue
                    ids = query["residues"]
                    regular = (b"H", b"G", b"I") if query["code"] == "H" else (b"E", b"B")
                    loss_counts = np.count_nonzero(~np.isin(native[:, ids], regular), axis=1)
                    for origin in config["validation_origins"]:
                        checks["registered_query_origins"] += 1
                        if origin + int(h) >= len(native) or 4 * loss_counts[origin] >= len(ids):
                            continue
                        ident = (config["track"], case["cluster"], case["system"], temp,
                                 run.REPLICA, query["query"], origin)
                        row = scored.pop(ident)
                        prefix = loss_counts[origin-2:origin+1] / len(ids)
                        max_prefix_delta = max(max_prefix_delta, float(np.max(np.abs(prefix - prefixes[ident]))))
                        above = 4 * loss_counts[origin+1:origin+17] >= len(ids)
                        onset = next((i+1 for i in range(14) if all(above[i:i+3])), None)
                        if onset != row["event_lead"] or row["probabilities"] != forecasts[ident]:
                            raise ValueError(f"independent onset or saved forecast mismatch for {ident}")
                        checks["eligible_query_origins"] += 1
                        checks["positive_query_origins"] += int(onset is not None)
                        for method, values in forecasts[ident].items():
                            expected = sum((p-int(onset is not None))**2 for p in values) / len(values)
                            max_score_delta = max(max_score_delta, abs(expected-row["scores"][method]))
                            protein_errors[temp, method, case["cluster"]].append(expected)
                            checks["window_method_scores"] += 1
    if scored or max_prefix_delta > 1e-7 or max_score_delta > 1e-15:
        raise ValueError("native prefix, risk-set, or Brier discrepancy")
    max_macro_delta = 0.
    for temp in config["temperatures"]:
        for method, old in summary["by_temperature"][str(temp)]["scores"]["T07"].items():
            means = [np.mean(v) for (t,m,_),v in protein_errors.items() if (t,m) == (temp,method)]
            max_macro_delta = max(max_macro_delta, float(abs(np.mean(means) - old["macro_score"])))
            checks["temperature_method_means"] += 1
    if max_macro_delta > 1e-14:
        raise ValueError("independent equal-cluster macro Brier changed")
    result = dict(config_sha256=summary["config_sha256"], summary_sha256=run.coverage._digest(args.run.with_suffix(".summary.json")),
        audit_source_sha256=run.coverage._digest(Path(__file__)), checks=dict(checks), max_prefix_delta=max_prefix_delta,
        max_window_brier_delta=max_score_delta, max_macro_brier_delta=max_macro_delta, elapsed_s=perf_counter()-started)
    run.coverage._write(args.run.with_suffix(".audit.json"), result)
    print(result)


if __name__ == "__main__":
    main()
