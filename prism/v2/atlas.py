"""Read-only ATLAS access for P2: build a :class:`Structure` and project series.

Only the frames the caller asks for are read.  Coordinates are stored in nm and
times in ns by :mod:`prism.data`; this module never re-scales units.  The
generation loop never touches real frames past the initial history — that is
enforced by :func:`prism.v2.dynamics.generate`, which accepts only the observed
window.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from prism import data
from prism.v2.operators import MappingSpec, Structure


AtlasReplica = data.Replica


def discover(atlas_root: str | Path, systems: list[str] | None = None,
             replicates=(1, 2, 3)) -> list[AtlasReplica]:
    """List replicas that exist on disk, without opening trajectories twice."""
    root = Path(atlas_root)
    names = systems or sorted(p.name for p in root.iterdir() if p.is_dir())
    out = []
    for name in names:
        pdb = root / name / f"{name}.pdb"
        if not pdb.exists():
            continue
        for rep in replicates:
            xtc = root / name / f"{name}_prod_R{rep}_fit.xtc"
            if not xtc.exists():
                continue
            out.append(data.inspect_atlas(pdb, rep))
    return out


def build_structure(replica: AtlasReplica, indices) -> Structure:
    """Static atom table + the requested frames only."""
    top = data.atlas_topology(replica.topology)
    sample = data.read_sample(replica, indices)
    masses = np.array([a.element.mass for a in top.atoms])
    residues = np.array([a.residue.index for a in top.atoms])
    residue_name = np.array([a.residue.name for a in top.atoms])
    atom_name = np.array([a.name for a in top.atoms])
    chain_id = np.array([a.residue.chain.chain_id for a in top.atoms])
    element = np.array([a.element.symbol for a in top.atoms])
    return Structure(
        xyz_nm=np.asarray(sample.xyz_nm, dtype=np.float64),
        mass=np.asarray(masses, dtype=np.float64),
        residue_index=np.asarray(residues, dtype=int),
        residue_name=residue_name.astype("U4"),
        atom_name=atom_name.astype("U4"),
        chain_id=chain_id.astype("U2"),
        element=element.astype("U2"),
    )


def project(replica: AtlasReplica, mapping: MappingSpec, indices) -> np.ndarray:
    """(len(indices), d) projected series for one replica."""
    structure = build_structure(replica, indices)
    return mapping.project(structure)


def stride_for(history_ns: float, horizon_ns: float, dt_ns: float,
               max_steps: int = 64) -> int:
    """Frames-per-step that keeps the total window inside ``max_steps``."""
    total_ns = history_ns + horizon_ns
    step_frames = max(1, int(round(total_ns / (max_steps * dt_ns))))
    return step_frames