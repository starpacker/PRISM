"""Extend the native-clock FastFolding distance benchmark within verified run envelopes."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import traceback

import numpy as np

from scripts import v2_fastfolding_linked_distance as linked
from scripts import v2_score_fastfolding_persistence as persistence
from scripts.v2_fastfolding_clock_link import _check_file_records, _record, _save


COUNT = 12
PARENT_SHA256 = {
    f"{linked.STEM}.config.json": "6d11d5dc5cf22528277a28ee41b8583c261499c980fee3a21cdaf9985bf72009",
    f"{linked.STEM}.json": "5fc12d4f378c4fd3b0a0af255c28060ca9a54301049168dd81fb91b52b45cfcf",
    "fastfolding_cln025_long_v1.config.json": "5944155d58ae13e8b7da1c169d820e7230738ea9be5989e5a8a43ff93c2d6478",
    "fastfolding_cln025_long_v1.summary.json": "56ba82c578dd573e76ef84141289ebc0b002ba63cdc7d87f6a4026191b00e753",
}


def interior_windows(left, right, *, count, frames):
    if count < 1 or frames < 1 or right - left < (count + 1) * frames:
        raise ValueError("the clock envelope cannot supply the requested nonoverlapping windows")
    return [left + k * (right - left) // (count + 1) for k in range(1, count + 1)]


def freeze(path):
    source = {name: _record(linked.OUT / name) for name in PARENT_SHA256}
    if {name: record["sha256"] for name, record in source.items()} != PARENT_SHA256:
        raise ValueError("an archived FastFolding clock envelope changed")
    docs = {name: json.loads(Path(record["path"]).read_bytes()) for name, record in source.items()}
    short = docs[f"{linked.STEM}.config.json"]
    short_result = docs[f"{linked.STEM}.json"]
    long = docs["fastfolding_cln025_long_v1.config.json"]
    long_result = docs["fastfolding_cln025_long_v1.summary.json"]
    if (short_result["config"]["sha256"] != source[f"{linked.STEM}.config.json"]["sha256"]
            or long_result["config"]["sha256"] != source["fastfolding_cln025_long_v1.config.json"]["sha256"]
            or any(short[key] != long[key] for key in ("clock_directory", "step_ps", "first_time_ps", "index_offset"))):
        raise ValueError("the archived clock grids or provenance disagree")
    frames = 1 + (short["observation_ns"] + short["forecast_ns"]) * 1000 // short["step_ps"]
    cln_run = dict(protein_group="CLN025", run_directory_name=Path(long["raw_directory"]).name,
                   raw_directory=long["raw_directory"], clock_aliases=long["clock_aliases"],
                   raw_reference_pdb=long["raw_reference_pdb"])
    runs = []
    for run in [*short["runs"], cln_run]:
        name = run["run_directory_name"]
        archived = (long_result["windows"] if name == cln_run["run_directory_name"] else
                    [row for row in short_result["windows"] if row["run_directory_name"] == name])
        anchors = sorted(row["first_frame"] for row in archived if row["verified_frames"] > 0)
        if len(anchors) < 2:
            raise ValueError(f"insufficient geometry-linked anchors for {name}")
        candidates = interior_windows(anchors[0], anchors[-1], count=COUNT, frames=frames)
        if any(start <= row["last_frame"] and row["first_frame"] < start + frames
               for start in candidates for row in archived):
            raise ValueError(f"the proposed windows intersect the prior development windows for {name}")
        runs.append(dict(run, candidate_first_frames=candidates, clock_envelope_first_frames=[anchors[0], anchors[-1]]))
    cfg = dict(short, schema="prism-fastfolding-t01-linked-expanded-v1", runs=runs,
               scope="new development windows within archived clock envelopes, persistence reference",
               selection="12 equally spaced interior starts per source; prior windows excluded; no labels used",
               source_code=[*short["source_code"], _record(Path(__file__).resolve()),
                            _record(Path(persistence.__file__).resolve())],
               parents=list(source.values()),
               code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    _save(path, cfg)
    return cfg


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.out_dir
    parts = (".config.json", ".prefix.json", ".truth.json", ".json", ".persistence.json", ".summary.json", ".failure.json")
    paths = {part: out / f"{linked.STEM}{part}" for part in parts}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError(out)
    cfg = freeze(paths[".config.json"])
    config = _record(paths[".config.json"])
    print(config, flush=True)
    try:
        _check_file_records(cfg["parents"])
        linked.audit(paths[".config.json"], out)
        persistence.score(paths[".json"], paths[".persistence.json"])
        scored = json.loads(paths[".persistence.json"].read_bytes())
        coverage = json.loads(paths[".json"].read_bytes())
        groups = defaultdict(list)
        for run in cfg["runs"]:
            name = run["run_directory_name"]
            groups[run["protein_group"]].append(scored["per_source_directory"].get(name))
        by_protein = {}
        for group, runs in sorted(groups.items()):
            present = [row for row in runs if row is not None]
            by_protein[group] = dict(scored_sources=len(present), declared_sources=len(runs),
                windows=sum(row["windows"] for row in present),
                source_mean_crps_nm=float(np.mean([row["mean_crps_nm"] for row in present])) if present else None)
        valid = [row["source_mean_crps_nm"] for row in by_protein.values() if row["scored_sources"] > 0]
        _save(paths[".summary.json"], dict(config=config, coverage=_record(paths[".json"]),
            persistence=_record(paths[".persistence.json"]), verified_windows=coverage["verified_windows"],
            candidates=coverage["candidate_windows"], verified_frames=coverage["verified_frames"],
            independent_replica_claim=False, by_protein=by_protein, equal_protein_mean_crps_nm=float(np.mean(valid))))
    except Exception:
        _save(paths[".failure.json"], dict(config=config, error=traceback.format_exc()))
        raise
    print(paths[".summary.json"], by_protein)


if __name__ == "__main__":
    main()
