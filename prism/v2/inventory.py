"""P0 dataset inventory (design v2.0 §6, §10).

Only file metadata is read here: names, sizes, frame counts and time steps.
Raw trajectories stay read-only and are never copied.  Two datasets are
expected locally (ATLAS and mdCATH); anything else is recorded as missing
rather than assumed.

Every entry carries ``status`` in {"available", "missing"} plus the concrete
reason, so an audit can distinguish "not measured" from "measured and absent".
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
import re
import struct

import numpy as np

MDCATH_STRIDE_PS = 1000.0  # RESEARCH_PLAN.md and prism.data

#: Declared but not present locally; recorded so P0 does not silently skip them.
DECLARED_DATASETS = {
    "FastFolding": "folding/unfolding trajectories; not installed locally, "
                   "requires separate approval to download",
}


@dataclass(frozen=True)
class ReplicaInfo:
    path: str
    n_frames: int | None = None
    dt_ps: float | None = None
    n_atoms: int | None = None
    error: str | None = None


@dataclass(frozen=True)
class SystemInfo:
    dataset: str
    system: str
    files: tuple[ReplicaInfo, ...] = ()
    n_atoms: int | None = None
    n_residues: int | None = None
    temperatures_k: tuple[float, ...] = ()
    note: str = ""
    error: str | None = None
    has_hydrogens: bool | None = None

    @property
    def n_frames_per_replica(self):
        counts = {r.n_frames for r in self.files if r.n_frames}
        return sorted(counts) if len(counts) > 1 else (counts.pop() if counts else None)


# --------------------------------------------------------------------------
# ATLAS
# --------------------------------------------------------------------------

_ATLAS_REPLICA = re.compile(r"_R(\d+)_fit\.xtc$")


def atlas_systems(root: str | Path, limit: int | None = None,
                  offset: int = 0) -> list[SystemInfo]:
    root = Path(root)
    out = []
    entries = sorted(p for p in root.iterdir() if p.is_dir())
    entries = entries[offset:offset + limit if limit else None]
    for entry in entries:
        pdb = entry / f"{entry.name}.pdb"
        replicas = sorted((p for p in entry.glob("*_fit.xtc")),
                          key=lambda p: int(_ATLAS_REPLICA.search(p.name).group(1))
                          if _ATLAS_REPLICA.search(p.name) else 0)
        info = [_xtc_metadata(p, pdb if pdb.exists() else None) for p in replicas]
        out.append(SystemInfo(
            dataset="ATLAS", system=entry.name, files=tuple(info),
            n_atoms=next((r.n_atoms for r in info if r.n_atoms), None),
            n_residues=_count_pdb_residues(pdb) if pdb.exists() else None,
            note="protein-only, PBC removed, aligned; 300 K",
        ))
    return out


#: XTC on-disk geometry, decoded from mdtraj's ``xtc.pyx``.  For more than 9
#: atoms each record is an 88-byte header, a 4-byte payload length word, and a
#: 4-byte padded coordinate payload.  Files with <= 9 atoms use a compact
#: 56-byte header and a fixed 12-byte payload per atom, with no padding.
_XTC_HEADER = 11 * 4 + 2 * 4 + 9 * 4                     # 88
_XTC_RECORD_OVERHEAD = _XTC_HEADER + 4                   # 92
_XTC_SHORT_HEADER = 3 * 4 + 4 + 9 * 4 + 4                 # 56
_XTC_SHORT_BYTES_PER_ATOM = 12


def count_xtc_frames(path: str | Path) -> tuple[int, bool]:
    """Count XTC records by walking the length words; never decode coordinates.

    ``len(file)`` on an mdtraj XTC handle pulls the whole payload through the
    buffered XDR reader (tens of MB per file, ~10000 syscalls), which turns a
    full ATLAS inventory into ~676 GB of I/O.  Walking an mmap touches only the
    page containing each length word, and the kernel's readahead turns that
    into a sequential stream.  Files with <= 9 atoms are sized arithmetically,
    exactly as mdtraj does.

    Returns ``(n_frames, exact)`` where ``exact`` says the last record ended
    precisely at EOF -- a False means the file is truncated or not XTC.
    """
    size = os.stat(path).st_size
    with open(path, "rb") as handle:
        head = handle.read(8)
        if len(head) < 8:
            return 0, False
        natoms = struct.unpack(">i", head[4:8])[0]
        if natoms <= 0:
            return 0, False
        if natoms <= 9:
            record = _XTC_SHORT_HEADER + _XTC_SHORT_BYTES_PER_ATOM * natoms
            n = size // record
            return n, n > 0 and n * record == size
        if size <= _XTC_RECORD_OVERHEAD:
            return 0, False
        mm = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        # The walk touches one length word a frame apart.  Letting the kernel
        # fault them in one at a time costs ~4 KB random reads, which is
        # ruinous on a cold network mount; asking for the whole file up front
        # turns this into one sequential read (412 MB/s vs 39 MB/s measured).
        # Where populate is unsupported, plain readahead is still the fallback.
        if hasattr(mm, "madvise"):
            populate = getattr(mmap, "MADV_POPULATE_READ", None)
            mm.madvise(populate if populate is not None else mmap.MADV_WILLNEED)
        try:
            pos = 0
            n = 0
            while pos + _XTC_HEADER + 4 <= size:
                blen = struct.unpack_from(">i", mm, pos + _XTC_HEADER)[0]
                if blen < 0:                     # corrupt length word
                    return n, False
                blen += 3 - ((blen + 3) & 3)      # 4-byte padding
                pos += _XTC_RECORD_OVERHEAD + blen
                n += 1
            return n, pos == size
        finally:
            mm.close()


def _xtc_metadata(path: Path, top: Path | None) -> ReplicaInfo:
    """Read only the header + first two frames; never load the trajectory."""
    try:
        import mdtraj as md

        n, exact = count_xtc_frames(path)
        if not exact:
            raise ValueError(f"XTC record walk left {path.stat().st_size} bytes "
                             f"unaligned after {n} frames; file is truncated")
        # Header + two frames only; no topology, no coordinates kept.
        with md.open(str(path), mode="r") as f:
            xyz, time_, _step, _box = f.read(n_frames=2)
        dt = float(time_[1] - time_[0]) if len(time_) > 1 else None
        return ReplicaInfo(str(path), n_frames=int(n), dt_ps=dt,
                           n_atoms=int(xyz.shape[1]))
    except Exception as exc:                                   # pragma: no cover
        return ReplicaInfo(str(path), error=f"{type(exc).__name__}: {exc}")


def _count_pdb_residues(pdb: Path) -> int | None:
    try:
        seen = set()
        with pdb.open() as handle:
            for line in handle:
                if line.startswith(("ATOM", "HETATM")):
                    seen.add((line[21], line[22:27]))
        return len(seen) or None
    except Exception:                                          # pragma: no cover
        return None


# --------------------------------------------------------------------------
# mdCATH
# --------------------------------------------------------------------------


def mdcath_systems(root: str | Path, limit: int | None = None,
                   offset: int = 0) -> list[SystemInfo]:
    root = Path(root)
    files = sorted(root.glob("mdcath_dataset_*.h5"))
    files = files[offset:offset + limit if limit else None]
    return [_h5_metadata(p) for p in files]


def _h5_metadata(path: Path) -> SystemInfo:
    try:
        import h5py

        with h5py.File(str(path), "r") as f:
            key = next(k for k in f if not k.startswith("_"))
            group = f[key]
            temps = sorted(float(t) for t in group if _is_temp(t))
            n_atoms = int(group["element"].shape[0])
            # element is stored as variable-length bytes: b'H', not 'H'
            elements = {_text(e) for e in group["element"][:50]}
            replicas = []
            n_residues = 0
            dssp_present = False
            frames = set()
            for t in temps:
                tkey = str(int(t))
                if tkey not in group:
                    continue
                for rep in sorted(group[tkey]):
                    rep_group = group[tkey][rep]
                    coords = rep_group["coords"]
                    if "dssp" in rep_group:
                        dssp_present = True
                        n_residues = max(n_residues, int(rep_group["dssp"].shape[1]))
                    frames.add(int(coords.shape[0]))
                    replicas.append(ReplicaInfo(
                        f"{path}:{key}/{tkey}/{rep}",
                        n_frames=int(coords.shape[0]), n_atoms=int(coords.shape[1]),
                        dt_ps=MDCATH_STRIDE_PS,
                    ))
        return SystemInfo(
            dataset="mdCATH", system=key, files=tuple(replicas), n_atoms=n_atoms,
            n_residues=n_residues or None, temperatures_k=tuple(temps),
            has_hydrogens="H" in elements,
            note=f"1 ns sampling; {len(temps)} temperatures; "
                 f"dssp={'yes' if dssp_present else 'no'}; "
                 f"natoms={n_atoms}",
        )
    except Exception as exc:                                   # pragma: no cover
        return SystemInfo("mdCATH", path.stem, error=f"{type(exc).__name__}: {exc}")


def _text(value) -> str:
    """h5py returns variable-length strings as bytes; normalise either form."""
    if isinstance(value, (bytes, bytearray)):
        return value.decode("ascii", "replace").strip()
    return str(value).strip()


def _is_temp(value):
    try:
        float(value)
        return True
    except ValueError:
        return False




# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------


def _dir_size(path: Path) -> int:
    total = 0
    for base, _, files in os.walk(path):
        for name in files:
            try:
                total += (Path(base) / name).stat().st_size
            except OSError:
                pass
    return total


def summarise(systems: list[SystemInfo], root: str | Path,
              size: bool = False) -> dict:
    ok = [s for s in systems if s.error is None]
    counts = {}
    for s in ok:
        n = s.n_frames_per_replica
        counts[f"{s.dataset}:frames={n}"] = counts.get(f"{s.dataset}:frames={n}", 0) + 1
    return {
        "root": str(root),
        "n_systems": len(systems),
        "n_ok": len(ok),
        "n_error": len(systems) - len(ok),
        "errors": [{"system": s.system, "error": s.error}
                   for s in systems if s.error][:50],
        "frame_count_histogram": dict(sorted(counts.items())),
        # walking 3.3 T of mdCATH costs minutes and adds no audit value; opt in.
        "size_bytes": _dir_size(Path(root)) if size and Path(root).exists() else None,
        "size_measured": bool(size),
    }


def dataset_facts(systems: list[SystemInfo]) -> dict:
    """Measured per-dataset facts used by coverage (no wishful fields)."""
    ok = [s for s in systems if s.error is None and s.files]
    duration_counts = Counter(round((r.n_frames - 1) * r.dt_ps / 1000.0, 3)
                              for s in ok for r in s.files
                              if r.n_frames and r.dt_ps and not r.error)
    durations = sorted(duration_counts)
    per_system = [len(s.files) for s in ok]
    return {
        "n_ok": len(ok),
        "n_systems_on_disk": len(systems),
        "duration_ns_per_replica": durations[0] if len(durations) == 1 else (
            durations if durations else None),
        "duration_values_ns": durations,
        "duration_replica_counts": dict(sorted(duration_counts.items())),
        "n_replicas": max(per_system) if per_system else None,
        "n_replicas_values": sorted(set(per_system)),
        "temperatures_k": sorted({t for s in ok for t in s.temperatures_k}),
        "has_hydrogens": _has_hydrogens(systems),
        "has_dssp": any("dssp=yes" in s.note for s in ok),
        "frame_counts": sorted({r.n_frames for s in ok for r in s.files if r.n_frames}),
    }


def _has_hydrogens(systems: list[SystemInfo]) -> bool | None:
    """Any measured system with hydrogens; mdCATH records the flag at scan time.

    Returns None when nothing was measurable, so coverage can say "unknown"
    instead of silently treating an unopened file as hydrogen-free.
    """
    measured = False
    for s in systems:
        if s.has_hydrogens is not None:
            measured = True
            if s.has_hydrogens:
                return True
        elif s.dataset == "ATLAS" and s.files:
            pdb = Path(s.files[0].path).with_name(f"{s.system}.pdb")
            if not pdb.exists():
                continue
            measured = True
            with pdb.open() as handle:
                for line in handle:
                    if line.startswith("ATOM") and line[76:78].strip() == "H":
                        return True
    return False if measured else None


def to_dict(s: SystemInfo) -> dict:
    return {
        "dataset": s.dataset, "system": s.system,
        "files": [{"path": r.path, "n_frames": r.n_frames, "dt_ps": r.dt_ps,
                   "n_atoms": r.n_atoms, "error": r.error} for r in s.files],
        "n_atoms": s.n_atoms, "n_residues": s.n_residues,
        "temperatures_k": list(s.temperatures_k),
        "n_frames_per_replica": s.n_frames_per_replica,
        "note": s.note, "error": s.error,
        "has_hydrogens": s.has_hydrogens,
    }


def from_dict(d: dict) -> SystemInfo:
    return SystemInfo(
        dataset=d["dataset"], system=d["system"],
        files=tuple(ReplicaInfo(**f) for f in d.get("files", [])),
        n_atoms=d.get("n_atoms"), n_residues=d.get("n_residues"),
        temperatures_k=tuple(d.get("temperatures_k", ())),
        note=d.get("note", ""), error=d.get("error"),
        has_hydrogens=d.get("has_hydrogens"))


def file_listing_hash(systems: list[SystemInfo]) -> str:
    payload = json.dumps(
        [(s.dataset, s.system, [(Path(r.path).name, r.n_frames) for r in s.files],
          s.n_atoms, s.temperatures_k) for s in systems],
        sort_keys=True, separators=(",", ":"))
    return sha256(payload.encode()).hexdigest()