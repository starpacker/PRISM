"""Freeze and verify original CLN025 FastFolding windows using a linked old clock export."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import mdtraj as md
import numpy as np

from prism.v2.fastfolding_audit import _pdb_atom_keys, file_sha256
from prism.v2.fastfolding_clock_link import read_linked_frame
from scripts.audit_phase5_event_windows import event_counts


ROOT = Path(__file__).resolve().parents[1]
RAW = Path("/liuyutian/folddata/FastFolding/CLN025-0-protein")
CLOCK = Path("/liuyutian/folddata/preprocessed/preprocessedfold")
AEVUM = Path("/liuyutian/Aevum")
EVENTS = AEVUM / "systems/cln025_apo_5awl_A_v1/events"
OUT = ROOT / "results/benchmark"
CONFIG = OUT / "fastfolding_cln025_native_v1.config.json"
RESULT = OUT / "fastfolding_cln025_native_v1.json"
SOURCES = [
    ROOT / "scripts/v2_fastfolding_clock_link.py",
    ROOT / "prism/v2/fastfolding_clock_link.py",
    ROOT / "prism/v2/fastfolding_audit.py",
    ROOT / "prism/gating.py",
    ROOT / "scripts/audit_phase5_event_windows.py",
    AEVUM / "evaluations/when/extract.py",
    AEVUM / "evaluations/when/geometry.py",
]


def _record(path):
    return {"path": str(path), "sha256": file_sha256(path)}


def _save(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(document, f, indent=2, allow_nan=False)
        f.write("\n")


def _sidecar_name(frame, cfg):
    return (f"protein_frame{frame + cfg['index_offset']}_"
            f"{cfg['first_time_ps'] + frame * cfg['step_ps']}ps.pkl")


def freeze(out):
    aliases = ["chignolin", "chignolin_340K_106ms"]
    link = {"index_offset": 10_000, "first_time_ps": 200, "step_ps": 200}
    anchor_frames = [17_200, 170_308, 381_634, 428_698]
    aliases_evidence = []
    for n in (17_200, 309_907):
        name = _sidecar_name(n, link)
        records = [_record(CLOCK / folder / name) for folder in aliases]
        if len({r["sha256"] for r in records}) != 1:
            raise ValueError(f"Clock aliases differ at predeclared frame {n}")
        aliases_evidence.append({"raw_index": n, "alias_file_records": records})
    cfg = {
        "schema": "prism-fastfolding-cln025-native-development-v1",
        **link,
        "raw_directory": str(RAW),
        "clock_directory": str(CLOCK),
        "clock_aliases": aliases,
        "alias_duplicate_evidence": aliases_evidence,
        "raw_reference_pdb": _record(RAW / f"{RAW.name}_ref.pdb"),
        "clock_source_lineage": (
            "Local preprocessedfold/metadata.csv retains named source PDBs from "
            "/gpfs/share/home/2201111701/MujieLin/MDdata/DE_Shaw_protein_folding/chignolin. "
            "That filesystem is absent here. Verify every frame by coordinate linkage "
            "to local clock-labelled processed files. No extrapolation outside verified windows."
        ),
        "anchor_file_indices": anchor_frames,
        "candidate_first_frames": [17_200, 75_985, 134_772, 193_556,
                                   252_342, 311_127, 369_913, 428_698],
        "selection": "fixed, roughly evenly spaced between the outer geometry-matched anchors; "
                     "no event labels used",
        "max_ca_pair_distance_error_angstrom": .005,
        "observation_ns": 2,
        "forecast_ns": 16,
        "legacy_observation_ns": .7,
        "mother_group": "FastFolding/CLN025-0-protein",
        "event_definitions": [_record(EVENTS / f"hairpin_{name}.yaml")
                              for name in ("folding", "unfolding")],
        "source_code": [_record(path) for path in SOURCES],
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                               text=True).strip(),
    }
    _save(out, cfg)


def _verify_window(first, cfg, reference):
    raw, clock = Path(cfg["raw_directory"]), Path(cfg["clock_directory"])
    stride = cfg["step_ps"]
    n_history = cfg["observation_ns"] * 1000 // stride
    n_future = cfg["forecast_ns"] * 1000 // stride
    last = first + n_history + n_future
    row = {"first_frame": first, "origin_frame": first + n_history, "last_frame": last,
           "first_time_ps": cfg["first_time_ps"] + first * stride,
           "origin_time_ps": cfg["first_time_ps"] + (first + n_history) * stride,
           "last_time_ps": cfg["first_time_ps"] + last * stride}
    source_hashes, errors, failures, positions, routes = sha256(), [], [], [], Counter()
    for frame in range(first, last + 1):
        raw_file = raw / "complex" / f"{raw.name}_frame{frame}.pdb"
        name = _sidecar_name(frame, cfg)
        sidecar = None
        try:
            raw_bytes = raw_file.read_bytes()
            for alias in cfg["clock_aliases"]:
                sidecar_file = clock / alias / name
                try:
                    sidecar = sidecar_file.read_bytes()
                except FileNotFoundError:
                    continue
                routes[alias] += 1
                break
            if sidecar is None:
                raise ValueError("No clock sidecar for exact frame and timestamp")
            xyz, error = read_linked_frame(
                raw_bytes, reference, sidecar, sidecar_file.name, raw_index=frame,
                index_offset=cfg["index_offset"], step_ps=stride, first_time_ps=cfg["first_time_ps"],
                tolerance_angstrom=cfg["max_ca_pair_distance_error_angstrom"],
            )
        except (OSError, ValueError) as exc:
            failures.append({"frame": frame, "reason": str(exc)})
            continue
        source_hashes.update(f"{frame}:{alias}/{name}\0".encode("ascii"))
        source_hashes.update(sha256(raw_bytes).digest() + sha256(sidecar).digest())
        positions.append(xyz)
        errors.append(error)
    row.update({
        "verified_frames": len(positions),
        "verified_pdb_and_sidecar_sha256": source_hashes.hexdigest(),
        "sidecar_alias_counts": dict(routes),
        "max_ca_pair_distance_error_angstrom": max(errors, default=None),
        "failures": failures,
        "status": "ready_for_development" if not failures else "incomplete_or_mismatched",
    })
    return row, np.asarray(positions) if not failures else None


def _check_file_records(records):
    for record in records:
        if file_sha256(record["path"]) != record["sha256"]:
            raise ValueError(f"Frozen file changed: {record['path']}")


def audit(config, out):
    start = perf_counter()
    cfg = json.loads(config.read_text())
    _check_file_records(cfg["source_code"] + cfg["event_definitions"] + [cfg["raw_reference_pdb"]])
    for evidence in cfg["alias_duplicate_evidence"]:
        _check_file_records(evidence["alias_file_records"])
    dt = cfg["step_ps"]
    if any(value * 1000 % dt for value in (cfg["observation_ns"], cfg["forecast_ns"])):
        raise ValueError("Frozen observation or forecast duration is off the physical time grid")
    ref = Path(cfg["raw_reference_pdb"]["path"])
    reference = ref.read_bytes()
    topology = md.load_topology(str(ref), standard_names=False)
    md_keys = [(atom.residue.resSeq, atom.name) for atom in topology.atoms]
    pdb_keys = [(int(residue[1:5]), name.decode("ascii")) for residue, _, name, _, _, _
                in _pdb_atom_keys(reference)]
    if md_keys != pdb_keys or len(set(md_keys)) != len(md_keys):
        raise ValueError("MDTraj order or residue identities changed relative to the PDB topology")

    with ThreadPoolExecutor(max_workers=8) as pool:
        verified = list(pool.map(lambda n: _verify_window(n, cfg, reference),
                                 cfg["candidate_first_frames"]))
    print(f"Frame linkage finished: {sum(xyz is not None for _, xyz in verified)} of "
          f"{len(verified)} windows admitted on the native grid", flush=True)

    sys.path.insert(0, str(AEVUM))
    try:
        from aevum.io import read_doc
        from evaluations.when.extract import extract_states

        atom_map = [
            {"author_residue": str(residue), "atom": name, "normalized_index": i}
            for i, (residue, name) in enumerate(md_keys)
        ]
        definitions = [read_doc(row["path"]) for row in cfg["event_definitions"]]
        for row, xyz in verified:
            if xyz is None:
                continue
            times_ns = np.arange(len(xyz), dtype=np.float64) * dt / 1000.
            traj = md.Trajectory(xyz / 10., topology, time=times_ns * 1000.)
            row["events"] = {}
            for spec in definitions:
                if dt / 1000. > spec["max_spacing_ns"]:
                    raise ValueError("Saved spacing exceeds the existing event resolution limit")
                states, _ = extract_states(traj, spec, atom_map)
                counts = event_counts(times_ns, np.asarray(states), spec["dwell_ns"],
                                      cfg["observation_ns"], cfg["forecast_ns"])
                row["events"][spec["event_id"]] = {
                    **counts, "dwell_ns": spec["dwell_ns"], "state_counts": dict(Counter(states))
                }
    finally:
        sys.path.remove(str(AEVUM))

    rows = [row for row, _ in verified]
    admitted = [row for row in rows if row["status"] == "ready_for_development"]
    summary = {}
    for spec in definitions:
        name = spec["event_id"]
        summary[name] = {key: sum(row["events"][name][key] for row in admitted)
                         for key in ("eligible", "hit")}
    outdoc = {
        "schema": cfg["schema"],
        "config": _record(config),
        "native_dt_ns": dt / 1000.,
        "observation_ns": cfg["observation_ns"],
        "forecast_ns": cfg["forecast_ns"],
        "candidate_windows": len(rows),
        "verified_timed_windows": len(admitted),
        "verified_timed_frames": sum(row["verified_frames"] for row in admitted),
        "original_protein_count": int(bool(admitted)),
        "mother_cluster_count": int(bool(admitted)),
        "independent_replica_count": 0,
        "registered_T17_coverage": "not_measured_here_forecast_is_under_100_ns",
        "registered_T18_coverage": "not_measured_here",
        "candidate_CLN025_event_totals": summary,
        "windows": rows,
        "elapsed_s": perf_counter() - start,
    }
    _save(out, outdoc)
    print(f"{out}: {summary}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "audit"])
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--out", type=Path, default=RESULT)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.config)
    else:
        audit(args.config, args.out)


if __name__ == "__main__":
    main()
