"""Audit local FastFolding references while preserving their provenance limits."""

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import mdtraj as md
import numpy as np

from prism.v2 import fastfolding_audit
from scripts.audit_phase5_event_windows import event_counts


ROOT = Path(__file__).resolve().parents[1]
FOLDING_ROOT = Path("/liuyutian/folddata/FastFolding")
AEVUM_ROOT = Path("/liuyutian/Aevum")
WORKBENCH = Path("/liuyutian/weiyan/metadata_transitions_2JOF-0-protein")
EARLIER_AUDIT = ROOT / "data/manifests/phase5_event_references.json"
LOCAL_CLOCK_NOTE = Path("/liuyutian/folding/FoldFlow/docs/TRAINING_NOISE_PROPOSALS.md")
HISTORY_NS = 0.7
HORIZON_NS = 16.0


def _digest(path):
    return {"path": str(path), "sha256": fastfolding_audit.file_sha256(path)}


def _derived_clock(directory):
    path = directory / "trajectory.xtc"
    if not path.is_file():
        return {"path": str(path), "status": "not_found", "admissible_for_timed_windows": False}
    with md.open(str(path)) as handle:
        count = len(handle)
        _, times_ps, steps, _ = handle.read(count, atom_indices=np.array([0], dtype=int))
    index_file = directory / "frames_2JOF-0-protein.txt"
    indices = np.array([int(line) for line in index_file.read_text().splitlines() if line.strip()])
    return {
        "trajectory": _digest(path),
        "assembly_code": _digest(directory / "traj.py"),
        "source_index_list": _digest(index_file),
        "xtc_frames": count,
        "source_index_count": len(indices),
        "xtc_distinct_times_ps": len(np.unique(times_ps)),
        "xtc_distinct_steps": len(np.unique(steps)),
        "source_index_delta_counts": dict(Counter(str(delta) for delta in np.diff(indices))),
        "admissible_for_timed_windows": False,
        "status": "selection_derived_without_verified_source_clock",
    }


def _cln025_branch(archived, aevum, extract_states, read_doc, expected_sequence):
    path = aevum / Path(archived["trajectory"]).relative_to(AEVUM_ROOT)
    directory = path.parent
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    source_files = {name: _digest(directory / name)
                    for name in ("input.pdb", "topology.pdb", "trajectory.xtc", "times_ns.npy")}
    for name, record in source_files.items():
        if record["sha256"] != manifest["file_sha256"][name]:
            raise ValueError(f"Run file checksum differs from manifest: {record['path']}")
    stored_times = np.load(directory / "times_ns.npy", allow_pickle=False)
    topology = md.load_topology(str(directory / "topology.pdb"))
    protein_atoms = topology.select("protein")
    with md.open(str(path)) as handle:
        xyz, times_ps, steps, boxes = handle.read(atom_indices=protein_atoms)
    stride_ns = manifest["step_fs"] * manifest["report_every"] / 1e6
    clock = fastfolding_audit.verify_clock(
        times_ps / 1000.0, steps, stored_times, stride_ns, manifest["report_every"]
    )
    if clock["frames"] != manifest["frames"]:
        raise ValueError(f"Frame count differs from manifest: {path}")
    trajectory = md.Trajectory(xyz, topology.subset(protein_atoms), time=times_ps)
    trajectory.unitcell_vectors = boxes
    if [residue.name for residue in trajectory.topology.residues] != expected_sequence:
        raise ValueError(f"Development reference differs from audited CLN025 sequence: {path}")
    atom_map = [
        {"author_residue": str(atom.residue.resSeq), "atom": atom.name,
         "normalized_index": atom.index}
        for atom in trajectory.topology.atoms
    ]
    if not np.any(np.isclose(stored_times, HISTORY_NS, atol=1e-8, rtol=0)):
        raise ValueError(f"Frozen observation origin absent from verified clock: {path}")
    events = {}
    for name, expected in archived["events"].items():
        event_path = aevum / Path(expected["definition"]["path"]).relative_to(AEVUM_ROOT)
        definition_record = _digest(event_path)
        if definition_record["sha256"] != expected["definition"]["sha256"]:
            raise ValueError(f"Frozen event definition changed: {event_path}")
        definition = deepcopy(read_doc(event_path))
        for spec in definition.get("measurements", {}).values():
            if "reference_pdb" in spec:
                spec["reference_pdb"] = str(aevum / spec["reference_pdb"])
        labels, _ = extract_states(trajectory, definition, atom_map)
        counts = dict(Counter(labels))
        scores = event_counts(stored_times, np.asarray(labels), definition["dwell_ns"],
                              HISTORY_NS, HORIZON_NS)
        if counts != expected["states"] or any(expected[key] != value for key, value in scores.items()):
            raise ValueError(f"Frozen archived event replay changed: {name}, {path}")
        events[name] = {"definition": definition_record, "state_counts": counts, **scores}
    return {
        "manifest": _digest(manifest_path),
        "sources": source_files,
        "clock": clock,
        "protein_atoms": len(protein_atoms),
        "temperature_k": manifest["temperature_k"],
        "common_origin_sha256": manifest["input_sha256"],
        "velocity_seed": manifest["seeds"]["velocities"],
        "environment_id": manifest["environment_id"],
        "complete_window_at_frozen_origin": clock["last_time_ns"] >= HISTORY_NS + HORIZON_NS,
        "events": events,
    }


def _cln025_reference(archived, aevum, expected_sequence):
    if not aevum.is_dir():
        return {"status": "reference_checkout_not_found", "complete_windows": None}
    sys.path.insert(0, str(aevum))
    try:
        from aevum.io import read_doc
        from evaluations.when.extract import extract_states

        rows = [_cln025_branch(row, aevum, extract_states, read_doc, expected_sequence)
                for row in archived]
    finally:
        sys.path.remove(str(aevum))
    return {
        "status": "verified_shared_origin_development_reference",
        "history_ns": HISTORY_NS,
        "horizon_ns": HORIZON_NS,
        "branches": rows,
        "distinct_input_origins": len({row["common_origin_sha256"] for row in rows}),
        "distinct_velocity_seeds": len({row["velocity_seed"] for row in rows}),
        "complete_windows": sum(row["complete_window_at_frozen_origin"] for row in rows),
        "event_totals": {
            name: {
                "eligible_at_frozen_origin": sum(row["events"][name]["eligible"] for row in rows),
                "observed_hits": sum(row["events"][name]["hit"] for row in rows),
            }
            for name in sorted(rows[0]["events"])
        },
        "comparison_role": "same sequence, separate local simulation, shared initial structure",
        "admissible_for_independent_fastfolding_evaluation": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fastfolding-root", type=Path, default=FOLDING_ROOT)
    parser.add_argument("--aevum-root", type=Path, default=AEVUM_ROOT)
    parser.add_argument("--derived-2jof-root", type=Path, default=WORKBENCH)
    parser.add_argument("--out", type=Path, default=ROOT / "results/benchmark/fastfolding_readiness.json")
    args = parser.parse_args()
    start = perf_counter()
    earlier = json.loads(EARLIER_AUDIT.read_text())
    probe_starts = {
        row["directory"]: [item["start"] for item in row.get("file_index_checks", ())]
        for row in earlier["fastfolding"]
    }
    runs = fastfolding_audit.audit_snapshot_runs(args.fastfolding_root, probe_starts)
    n_probes = sum(len(row["probes"]) for row in runs)
    failed = [(row["directory"], probe["first_filename_index"])
              for row in runs for probe in row["probes"]
              if not probe["consistent_reference_atom_keys"]]
    sequence = next(row["reference"]["observed_residue_names"]
                    for row in runs if row["directory"] == "CLN025-0-protein")
    print(f"Snapshot audit: {len(runs)} directories, {n_probes} blocks, {len(failed)} failed", flush=True)
    derived = _derived_clock(args.derived_2jof_root)
    development = _cln025_reference(earlier["other_reference"]["cln025"], args.aevum_root, sequence)
    output = {
        "schema": "prism-benchmark-fastfolding-readiness-v1",
        "status": "snapshots_located_timed_original_runs_unverified",
        "scope": "bounded numbered PDB probes and exact replay of existing CLN025 development labels",
        "root": str(args.fastfolding_root),
        "earlier_audit": _digest(EARLIER_AUDIT),
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                               text=True).strip(),
        "source_sha256": [_digest(path) for path in (
            Path(__file__), ROOT / "prism/v2/fastfolding_audit.py",
            ROOT / "scripts/audit_phase5_event_windows.py",
            ROOT / "prism/gating.py",
            args.aevum_root / "evaluations/when/extract.py",
            args.aevum_root / "evaluations/when/geometry.py",
        ) if path.is_file()],
        "protein_names": len({row["protein"] for row in runs}),
        "numbered_run_directories": len(runs),
        "numbered_probe_blocks": n_probes,
        "numbered_probe_frames_per_block": 8,
        "numbered_probe_failures": failed,
        "physical_time_admitted_original_runs": 0,
        "original_folding_event_count": None,
        "original_folding_path_event_count": None,
        "local_candidate_time_note": _digest(LOCAL_CLOCK_NOTE) if LOCAL_CLOCK_NOTE.is_file() else None,
        "clock_note_status": "A secondary 200 ps statement is linked to a derived stride=k3 analysis. "
                             "The original run and frame-to-time mapping remain unverified.",
        "derived_2jof_xtc": derived,
        "snapshot_runs": runs,
        "cln025_development": development,
        "elapsed_s": perf_counter() - start,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"{args.out}: {output['protein_names']} protein names, "
          f"{development['complete_windows']} CLN025 development windows", flush=True)


if __name__ == "__main__":
    main()
