"""Read-only FastFolding snapshot and reference clock audit."""

from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from hashlib import file_digest, sha256
import math
from pathlib import Path
import re

import numpy as np


RUN_DIRECTORY = re.compile(r"(?P<protein>.+)-(?P<run>\d+)-protein")
PDB_CLOCK_FIELD = re.compile(r"\b(?:TIME|TIMESTEP|STEP)\s*[:=]", re.IGNORECASE)


def file_sha256(path):
    with Path(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def _pdb_atom_keys(payload):
    keys = []
    for line in payload.splitlines():
        if line.startswith(b"ATOM  "):
            if len(line) < 54 or not all(
                math.isfinite(float(line[start:start + 8])) for start in (30, 38, 46)
            ):
                raise ValueError("Invalid ATOM coordinate")
            keys.append((line[21:27], line[17:20], line[12:16].strip(), line[16:17],
                         line[76:78].strip(), line[6:11]))
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Missing or duplicated ATOM identities")
    return tuple(keys)


def _reference_metadata(keys, payload):
    residues = {}
    for residue, name, atom, _, _, _ in keys:
        residues.setdefault((residue, name), set()).add(atom)
    author_keys = Counter(key[:-1] for key in keys)
    return {
        "sha256": sha256(payload).hexdigest(),
        "atom_count": len(keys),
        "hydrogen_count": sum(element in (b"H", b"D") for _, _, _, _, element, _ in keys),
        "author_atom_key_collision_count": sum(count > 1 for count in author_keys.values()),
        "ca_count": sum(b"CA" in atoms for atoms in residues.values()),
        "residue_count": len(residues),
        "complete_backbone_residues": sum({b"N", b"CA", b"C", b"O"} <= atoms
                                          for atoms in residues.values()),
        "observed_residue_names": [name.decode("ascii") for _, name in residues],
    }


def _probe_frames(folder, run, start, count, reference_keys):
    missing, mismatched, invalid = [], [], []
    examples = set()
    titles = set()
    digest = sha256()
    for index in range(start, start + count):
        path = folder / f"{run}_frame{index}.pdb"
        try:
            payload = path.read_bytes()
        except FileNotFoundError:
            missing.append(index)
            continue
        digest.update(f"{index}:".encode("ascii") + sha256(payload).digest())
        for line in payload.decode("ascii", errors="replace").splitlines():
            if line.startswith("TITLE"):
                titles.add(line[10:].strip())
            if line.startswith(("TITLE", "REMARK")) and PDB_CLOCK_FIELD.search(line):
                examples.add(line.rstrip())
        try:
            keys = _pdb_atom_keys(payload)
        except ValueError:
            invalid.append(index)
        else:
            if keys != reference_keys:
                mismatched.append(index)
    return {
        "first_filename_index": start,
        "last_filename_index": start + count - 1,
        "complete_numbering": not missing,
        "consistent_reference_atom_keys": not (missing or mismatched or invalid),
        "missing_indices": missing,
        "atom_key_mismatch_indices": mismatched,
        "invalid_coordinate_indices": invalid,
        "pdb_titles": sorted(titles),
        "candidate_clock_metadata_fields": sorted(examples),
        "present_frames_sha256": digest.hexdigest(),
    }


def audit_snapshot_runs(root, probe_starts, *, probe_frames=8, workers=8):
    """Probe bounded contiguous filename blocks without assigning physical times."""
    if probe_frames < 2:
        raise ValueError("Probe blocks must have at least two frames")
    root = Path(root)
    directories = [
        (path, match)
        for path in sorted(root.iterdir())
        if (match := RUN_DIRECTORY.fullmatch(path.name)) and (path / "complex").is_dir()
    ]

    def audit(job):
        path, match = job
        reference_path = path / f"{path.name}_ref.pdb"
        payload = reference_path.read_bytes()
        reference_keys = _pdb_atom_keys(payload)
        starts = sorted({0, *probe_starts.get(path.name, ())})
        probes = [
            _probe_frames(path / "complex", path.name, start, probe_frames, reference_keys)
            for start in starts
        ]
        present = [
            index
            for probe in probes
            for index in range(probe["first_filename_index"], probe["last_filename_index"] + 1)
            if index not in probe["missing_indices"]
        ]
        return {
            "directory": path.name,
            "protein": match["protein"],
            "directory_run_number": int(match["run"]),
            "reference_path": str(reference_path),
            "reference": _reference_metadata(reference_keys, payload),
            "minimum_observed_filename_index": min(present, default=None),
            "maximum_observed_filename_index": max(present, default=None),
            "probes": probes,
            "physical_time_grid_ns": None,
            "independent_parent_id": None,
            "admissible_for_timed_windows": False,
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(audit, directories))


def verify_clock(times_ns, steps, stored_times_ns, stride_ns, step_stride):
    """Check every trajectory timestamp and step against independent run metadata."""
    times = np.asarray(times_ns, dtype=float)
    stored = np.asarray(stored_times_ns, dtype=float)
    steps = np.asarray(steps, dtype=np.int64)
    if (times.ndim != 1 or times.size < 2 or stored.shape != times.shape
            or not np.isfinite(stride_ns) or stride_ns <= 0
            or not np.allclose(times, np.arange(len(times)) * stride_ns, rtol=0, atol=1e-5)
            or not np.allclose(stored, times, rtol=0, atol=1e-5)):
        raise ValueError("Inconsistent trajectory clock")
    if step_stride <= 0 or steps.shape != times.shape or not np.all(np.diff(steps) == step_stride):
        raise ValueError("Inconsistent trajectory steps")
    return {
        "frames": len(times),
        "first_time_ns": float(stored[0]),
        "last_time_ns": float(stored[-1]),
        "native_dt_ns": float(stride_ns),
    }
