"""Task-independent geometric proposal grammar and split-frozen trajectory access."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256

import mdtraj as md
import numpy as np

from prism.data import inspect_atlas, read_sample
from prism.learned_geometry import OPS, Geometry, Task
from prism.splits import stable_rank


def split_cohort(global_rows, excluded, counts, seed):
    result = {}
    used = set(excluded)
    for fold, count in counts.items():
        rows = sorted((r for r in global_rows if r["dataset"] == "ATLAS" and r["split"] == fold
                       and 60 <= r["n_residues"] <= 300),
                      key=lambda r: stable_rank(seed, r["system"]))
        selected = []
        for row in rows:
            if row["cluster"] in used:
                continue
            used.add(row["cluster"])
            selected.append(row)
            if len(selected) == count:
                break
        if len(selected) != count:
            raise ValueError(f"not enough disjoint systems for {fold}")
        result[fold] = selected
    return result


def geometry_pool(structure):
    xyz = structure.xyz[0]
    top = structure.topology
    ca = np.array([a.index for a in top.atoms if a.name == "CA" and a.residue.is_protein])
    heavy = np.array([a.index for a in top.atoms if a.element.symbol != "H" and a.residue.is_protein])
    i, j = np.triu_indices(len(ca), k=3)
    dist = np.linalg.norm(xyz[ca[i]] - xyz[ca[j]], axis=-1)
    pair = [Geometry("distance", (int(ca[a]), int(ca[b])))
            for a, b in zip(i[dist < 1.75], j[dist < 1.75], strict=True)]
    # Heavy-atom distances include local contacts without any named task or residue.
    from scipy.spatial import cKDTree
    residue = np.array([a.residue.index for a in top.atoms])
    for a, b in cKDTree(xyz[heavy]).query_pairs(0.55, output_type="ndarray"):
        u, v = int(heavy[a]), int(heavy[b])
        if abs(residue[u] - residue[v]) > 2:
            pair.append(Geometry("distance", (u, v)))
    torsions = [Geometry("torsion", tuple(map(int, row)))
                for fn in (md.compute_phi, md.compute_psi, md.compute_chi1)
                for row in fn(structure)[0]]
    compactness, packing = [], []
    for i in range(0, len(ca), 3):
        nearest = np.argsort(np.linalg.norm(xyz[ca] - xyz[ca[i]], axis=-1), kind="stable")
        for size in (8, 16):
            region = tuple(sorted(map(int, ca[nearest[:size]])))
            compactness.append(Geometry("radius", region))
            packing.append(Geometry("contact_fraction", region))
    compactness.append(Geometry("radius", tuple(map(int, ca))))
    return [list(dict.fromkeys(v)) for v in (pair, torsions, compactness, packing)]


def make_registry(atlas, cohort, channels, seed):
    output = {}
    mix = (channels // 3, channels // 3, channels // 6, channels - 2*(channels//3) - channels//6)
    for fold, rows in cohort.items():
        for row in rows:
            name = row["system"]
            pdb = atlas / name / f"{name}.pdb"
            sample = md.load_pdb(str(pdb))
            rng = np.random.default_rng(int(stable_rank(seed, name)[:16], 16))
            coords, queries = [], []
            for pool, count in zip(geometry_pool(sample), mix, strict=True):
                if len(pool) < count + 4:
                    raise ValueError(f"{name} has too few operators")
                ix = rng.permutation(len(pool))
                library = [pool[n] for n in ix[:count]]
                coords.extend(library)
                targets = [*library[:4], *(pool[n] for n in ix[count:count+4])]
                for j, geom in enumerate(targets):
                    queries.append(Task(geom, (10, 25, 50)[j % 3]).to_dict())
                if fold != "train" and library[0].op == "distance":
                    geom = library[0]
                    threshold = float(geom.evaluate(sample.xyz[0])[0])
                    queries.append(Task(geom, 50, threshold, False, 3).to_dict())
            output[name] = {"fold": fold, "cluster": row["cluster"], "pdb_sha256": sha256(pdb.read_bytes()).hexdigest(),
                            "channels": [{"op": x.op, "atoms": list(x.atoms)} for x in coords],
                            "tasks": queries}
    return output


def describe_all(sources, target, reference, residues, horizon):
    query = np.asarray(target.atoms)
    q = reference[query]
    spatial = np.linalg.norm(reference[:, None] - q[None], axis=-1)
    seq = np.abs(residues[:, None] - residues[query])
    return [_describe(source, target, reference, horizon, query, q, spatial, seq) for source in sources]


def describe(source, target, reference, residues, horizon):
    return describe_all([source], target, reference, residues, horizon)[0]


def _describe(source, target, reference, horizon, query, q, spatial, seq):
    atoms = np.asarray(source.atoms)
    p = reference[atoms]
    origin = source.evaluate(reference)
    base = [*(source.op == op for op in OPS), float(origin[0]), float(origin[1]),
            np.log1p(len(atoms))/4, float(np.linalg.norm(p-p.mean(0), axis=-1).mean())]
    common = np.isin(atoms, query).sum()
    return [*base, *(target.op == op for op in OPS), common/len(atoms), common/len(query),
            np.exp(-spatial[atoms].min(axis=1)*4).mean(), np.exp(-seq[atoms].min(axis=1)/4).mean(),
            np.linalg.norm(p.mean(0)-q.mean(0)), horizon / 50]


@dataclass
class ProteinData:
    name: str
    sources: list
    tasks: list
    traits: np.ndarray
    geometry: np.ndarray
    truth: np.ndarray
    origins: np.ndarray
    atoms: list
    dt: float


def load_protein(atlas, name, row, replicas, frames, stride):
    pdb = atlas / name / f"{name}.pdb"
    if sha256(pdb.read_bytes()).hexdigest() != row["pdb_sha256"]:
        raise ValueError(f"reference topology changed: {name}")
    sample = md.load_pdb(str(pdb))
    ref = sample.xyz[0]
    atom_ids = np.array([a.residue.index for a in sample.topology.atoms])
    labels = [f"{a.residue}:{a.name}" for a in sample.topology.atoms]
    sources = [Geometry(x["op"], tuple(x["atoms"])) for x in row["channels"]]
    tasks = [Task.parse(x, len(ref)) for x in row["tasks"]]
    traits = np.array([describe_all(sources, t.geometry, ref, atom_ids, t.steps) for t in tasks],
                      dtype=np.float32)
    origins = np.array([t.geometry.evaluate(ref)[0] for t in tasks], dtype=np.float32)
    geometries, targets, time_steps = [], [], set()
    for replicate, start in replicas:
        trace = inspect_atlas(pdb, replicate)
        xyz = read_sample(trace, start + np.arange(frames)*stride).xyz_nm
        time_steps.add(trace.dt_ns * stride)
        geometries.append(np.stack([g.normalized(xyz, ref) for g in sources], axis=1))
        targets.append(np.stack([t.geometry.normalized(xyz, ref) for t in tasks], axis=1))
    if len(time_steps) != 1:
        raise ValueError("mixed physical time steps")
    return ProteinData(name, sources, tasks, traits, np.asarray(geometries, dtype=np.float32),
                       np.asarray(targets, dtype=np.float32), origins, labels, time_steps.pop())


def load_group(atlas, registry, names, replicas, frames, stride):
    def load(name):
        return load_protein(atlas, name, registry[name], replicas, frames, stride)
    with ThreadPoolExecutor(max_workers=8) as executor:
        return list(executor.map(load, names))
