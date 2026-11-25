"""Read-only trajectory access. Coordinates and timestamps use nm and ns."""
from dataclasses import dataclass
from pathlib import Path
import re

import h5py
import mdtraj as md
import numpy as np
from Bio.SeqUtils import seq1


@dataclass(frozen=True)
class Replica:
    dataset: str
    system: str
    path: Path
    topology: Path
    temperature_k: int
    replicate: int
    n_frames: int
    dt_ns: float
    sequence: str
    n_atoms: int
    source_version: str
    time_origin_ns: float = 0
    force_unit: str | None = None
    force_aligned: bool = False

    @property
    def n_residues(self):
        return len(self.sequence)


@dataclass(frozen=True)
class Sample:
    xyz_nm: np.ndarray
    time_ns: np.ndarray
    box_nm: np.ndarray | None


def atlas_topology(pdb):
    return md.load_pdb(str(pdb)).topology


def inspect_atlas(pdb, replicate):
    pdb = Path(pdb)
    system = pdb.stem
    path = pdb.with_name(f"{system}_prod_R{replicate}_fit.xtc")
    top = atlas_topology(pdb)
    sequence = "".join(seq1(r.name) for r in top.residues)
    with md.open(str(path)) as reader:
        n_frames = len(reader)
        xyz, times, steps, _ = reader.read(min(3, n_frames))
        if n_frames < 2 or top.n_atoms != xyz.shape[1]:
            raise ValueError(f"XTC/PDB shape mismatch or too short: {path}")
        reader.seek(n_frames - 1)
        _, last, last_step, _ = reader.read(1)
    dt = float(times[1] - times[0])
    if (dt <= 0 or not np.allclose(np.diff(times), dt)
            or not np.isclose(last[0] - times[0], dt * (n_frames - 1))
            or last_step[0] - steps[0] != (steps[1] - steps[0]) * (n_frames - 1)):
        raise ValueError(f"irregular XTC time grid: {path}")
    return Replica("ATLAS", system, path, pdb, 300, replicate, n_frames,
                   dt / 1000, sequence, top.n_atoms, "local_protein_fit_xtc",
                   float(times[0]) / 1000)


def md_group(handle):
    layout = handle.attrs.get("layout")
    if layout != "mdcath-only-protein-v1.0" or len(handle) != 1:
        raise ValueError(f"unexpected mdCATH layout: {handle.filename}")
    return handle[next(iter(handle))]


def mdcath_pdb_records(group):
    records = [line for line in group["pdbProteinAtoms"][()].decode().splitlines()
               if line.startswith(("ATOM  ", "HETATM"))]
    if len(records) != group.attrs["numProteinAtoms"]:
        raise ValueError(f"protein PDB atom rows disagree with mdCATH metadata: {group.name}")
    return records


def md_residue_keys(records):
    return [(line[72:76].strip(), line[21:22], line[22:27].strip()) for line in records]


def md_sequence(group):
    records = mdcath_pdb_records(group)
    keys = md_residue_keys(records)
    residues = [line[17:20].strip() for i, line in enumerate(records)
                if i == 0 or keys[i] != keys[i - 1]]
    if len(residues) != group.attrs["numResidues"]:
        raise ValueError(f"residue ordering disagrees with mdCATH metadata: {group.name}")
    aliases = {"HSD": "H", "HSE": "H", "HSP": "H"}
    return "".join(seq1(residue, custom_map=aliases) for residue in residues)


def inspect_mdcath(path, temperature_k, replicate):
    path = Path(path)
    with h5py.File(path) as handle:
        top = md_group(handle)
        system = top.name.strip("/")
        sequence = md_sequence(top)
        traj = top[str(temperature_k)][str(replicate)]
        coord = traj["coords"]
        n_frames, n_atoms = int(traj.attrs["numFrames"]), int(top.attrs["numProteinAtoms"])
        if coord.shape != (n_frames, n_atoms, 3) or coord.attrs.get("unit") != "Angstrom":
            raise ValueError(f"invalid mdCATH coordinates: {traj.name}")
        force = traj.get("forces")
        return Replica("mdCATH", system, path, path, temperature_k, replicate, n_frames, 1.0,
                       sequence, n_atoms, str(handle.attrs["layout"]),
                       force_unit=None if force is None else force.attrs.get("unit"),
                       force_aligned=force is not None and force.shape == coord.shape)


def read_sample(replica, indices):
    indices = np.asarray(indices)
    if (indices.ndim != 1 or not len(indices) or indices.dtype.kind not in "iu"
            or indices[0] < 0 or indices[-1] >= replica.n_frames or np.any(np.diff(indices.astype(np.int64)) <= 0)):
        raise ValueError("frame indices must be nonempty, strictly increasing integers within the trajectory")
    expected = replica.time_origin_ns + indices * replica.dt_ns
    if replica.dataset == "ATLAS":
        with md.open(str(replica.path)) as reader:
            reader.seek(int(indices[0]))
            differences = np.diff(indices.astype(np.int64))
            if not len(differences) or np.all(differences == differences[0]):
                stride = int(differences[0]) if len(differences) else 1
                xyz, time_ps, _, box = reader.read(n_frames=len(indices), stride=stride)
            else:
                frames = []
                for index in indices:
                    reader.seek(int(index))
                    frames.append(reader.read(1))
                xyz, time_ps, _, box = map(np.concatenate, zip(*frames, strict=True))
        times = time_ps.astype(np.float64) / 1000
        if len(times) != len(indices) or not np.allclose(times, expected, rtol=0, atol=1e-5):
            raise ValueError(f"unexpected XTC sample timestamps: {replica.path}")
    elif replica.dataset == "mdCATH":
        with h5py.File(replica.path) as handle:
            traj = handle[replica.system][str(replica.temperature_k)][str(replica.replicate)]
            xyz = traj["coords"][indices] / 10
            box = np.broadcast_to(traj["box"][:], (len(indices), 3, 3))
        times = expected
    else:
        raise ValueError(f"unknown data source {replica.dataset}")
    if xyz.shape != (len(indices), replica.n_atoms, 3) or not np.isfinite(xyz).all():
        raise ValueError(f"bad trajectory sample: {replica.path}")
    return Sample(xyz, times, box)


def atom_metadata(replica):
    """Return masses, contiguous residue indices, and covalent atom pairs."""
    if replica.dataset == "ATLAS":
        topology = atlas_topology(replica.topology)
        masses = np.array([a.element.mass for a in topology.atoms])
        residues = np.array([a.residue.index for a in topology.atoms])
        bonds = np.array([(a.index, b.index) for a, b in topology.bonds])
    else:
        with h5py.File(replica.path) as handle:
            group = handle[replica.system]
            psf = group["psf"][()].decode()
            records = mdcath_pdb_records(group)
        keys = md_residue_keys(records)
        residues = np.r_[0, np.cumsum([a != b for a, b in zip(keys[1:], keys[:-1], strict=True)])]
        atom_table = re.search(r"^\s*(\d+)\s+!NATOM[^\n]*\n", psf, re.MULTILINE)
        if atom_table is None:
            raise ValueError(f"PSF has no atom table: {replica.system}")
        rows = [line.split() for line in psf[atom_table.end():].splitlines()[:int(atom_table[1])]]
        protein_ids = [(int(line[72:76].strip()[1:]), line[22:27].strip(), line[12:16].strip())
                       for line in records]
        psf_ids = {(int(row[1][1:]), row[2], row[4]): (int(row[0]) - 1, float(row[7]))
                   for row in rows if re.fullmatch(r"P\d+", row[1])}
        ordered = [psf_ids[key] for key in protein_ids]
        atom_index = {i: j for j, (i, _) in enumerate(ordered)}
        masses = np.array([mass for _, mass in ordered])
        header = re.search(r"^\s*(\d+)\s+!NBOND[^\n]*\n", psf, re.MULTILINE)
        if header is None:
            raise ValueError(f"PSF has no bond table: {replica.system}")
        n_bonds = int(header[1])
        table = psf[header.end():].strip().split("\n\n", 1)[0]
        fields = table.split()
        pairs = np.array([int(x) - 1 for x in fields[:2 * n_bonds]]).reshape(n_bonds, 2)
        bonds = np.array([(atom_index[a], atom_index[b]) for a, b in pairs
                          if a in atom_index and b in atom_index])
    if (len(masses) != replica.n_atoms or not np.all(masses > 0) or residues[-1] + 1 != replica.n_residues
            or not len(bonds) or bonds.min() < 0 or bonds.max() >= replica.n_atoms):
        raise ValueError(f"invalid topology atom inventory: {replica.system}")
    return masses, residues, bonds
