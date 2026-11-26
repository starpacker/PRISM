"""Frozen, causal mdCATH data adapters for short-history structural instability."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import h5py
import numpy as np

from prism.data import md_group, md_residue_keys, mdcath_pdb_records


TASKS = ("radius", "native_contact", "block_distance", "instability")


def classify_dssp(dssp):
    codes = np.select([np.isin(dssp, [b"H", b"G", b"I"]), np.isin(dssp, [b"E", b"B"])], [1, 2], 0)
    regular = codes[0] != 0
    if not regular.any():
        return np.full(len(dssp), np.nan, dtype=np.float32)
    return (codes[:, regular] != codes[0, regular]).mean(1).astype(np.float32)


def event_outcome(values, decision, horizon, threshold, dwell):
    initial = values[..., decision]
    future = values[..., decision+1:decision+horizon+1]
    if future.shape[-1] != horizon or horizon < dwell:
        raise ValueError("event requires a complete future window with enough samples for the dwell")
    eligible = np.isfinite(initial) & (initial < threshold)
    sustained = np.lib.stride_tricks.sliding_window_view(future >= threshold, dwell, axis=-1).all(-1)
    return eligible, eligible & sustained.any(-1)


def backbone(group):
    records = mdcath_pdb_records(group)
    rows = {}
    for i, (key, line) in enumerate(zip(md_residue_keys(records), records, strict=True)):
        rows.setdefault(key, {})[line[12:16].strip()] = i
    if any(not {"N", "CA", "C"} <= set(v) for v in rows.values()):
        raise ValueError("incomplete backbone")
    return np.array([[r["N"], r["CA"], r["C"]] for r in rows.values()])


def freeze_cohort(registry, excluded, root, sizes, seed):
    result, used = {}, set(excluded)
    for fold, count in sizes.items():
        eligible = sorted((r for r in registry if r["split"] == fold and r["dataset"] == "mdCATH"
                           and 60 <= r["n_residues"] <= 300),
                          key=lambda r: sha256(f"{seed}:{r['system']}".encode()).hexdigest())
        picked = []
        for record in eligible:
            if record["cluster"] in used:
                continue
            path = root/f"mdcath_dataset_{record['system']}.h5"
            if not path.is_file():
                continue
            with h5py.File(path, "r") as file:
                try:
                    indices = backbone(md_group(file))
                except ValueError:
                    continue
            picked.append({**record, "file": path.name, "backbone": indices.tolist()})
            used.add(record["cluster"])
            if len(picked) == count:
                break
        if len(picked) != count:
            raise ValueError(f"not enough systems: {fold}")
        result[fold] = picked
    return result


def torsion(a, b, c, d):
    middle = c-b
    u = middle / np.linalg.norm(middle, axis=-1, keepdims=True).clip(1e-6)
    v, w = a-b, d-c
    v -= (v*u).sum(-1, keepdims=True)*u
    w -= (w*u).sum(-1, keepdims=True)*u
    return np.arctan2((np.cross(u, v)*w).sum(-1), (v*w).sum(-1))


def make_geometry(coords, count):
    n, ca, c = coords.transpose(2, 0, 1, 3)
    length = ca.shape[1]
    group = np.array_split(np.arange(length), count)
    centered = ca - ca.mean(axis=1, keepdims=True)
    reference = np.linalg.norm(ca[0, :, None] - ca[0, None], axis=-1)
    left, right = np.triu_indices(length, 4)
    i, j = left[reference[left, right] < .8], right[reference[left, right] < .8]
    if len(i) == 0:
        raise ValueError("no static native contacts")
    dist = np.linalg.norm(ca[:, i] - ca[:, j], axis=-1)
    retained = dist < .8
    nearby = reference.copy()
    nearby[np.abs(np.arange(length)[:, None] - np.arange(length)) < 4] = np.inf
    near = np.argsort(nearby, axis=1, kind="stable")[:, :4]
    neighbors = np.linalg.norm(ca[:, :, None]-ca[:, near], axis=-1)
    phi = np.pad(torsion(c[:, :-1], n[:, 1:], ca[:, 1:], c[:, 1:]), ((0,0),(1,0)))
    psi = np.pad(torsion(n[:, :-1], ca[:, :-1], c[:, :-1], n[:, 1:]), ((0,0),(0,1)))
    step = np.pad(np.linalg.norm(np.diff(ca, axis=1), axis=-1), ((0,0),(1,0)), mode="edge")
    p3 = np.pad(np.linalg.norm(ca[:, 3:]-ca[:, :-3], axis=-1), ((0,0),(0,3)), mode="edge")
    radial = np.linalg.norm(centered, axis=-1)
    xyz_groups = [ca[:, k] for k in group]
    centers = np.stack([x.mean(1) for x in xyz_groups], axis=1)
    separation = np.linalg.norm(np.diff(centers, axis=1), axis=-1).mean(1)
    radius = np.sqrt((radial**2).mean(1))
    base = np.stack([radius/radius[0]-1, retained.mean(1), separation/max(.01,separation[0])-1], axis=-1)
    tokens, static = [], []
    for k, x in zip(group, xyz_groups, strict=True):
        group_r = np.sqrt(((x-x.mean(1, keepdims=True))**2).sum(-1).mean(1))
        margin = np.isin(i,k) | np.isin(j,k)
        local_q = retained[:,margin].mean(1) if margin.any() else np.zeros(len(ca))
        features = [group_r, step[:,k].mean(1)/.38, p3[:,k].mean(1),
                    np.sin(phi[:,k]).mean(1), np.cos(phi[:,k]).mean(1),
                    np.sin(psi[:,k]).mean(1), np.cos(psi[:,k]).mean(1),
                    neighbors[:,k].mean((1,2)), radial[:,k].mean(1)/radius[0], local_q]
        tokens.append(np.stack(features, axis=-1))
        static.append([k.mean()/length, len(k)/20, group_r[0], margin.mean()])
    return (np.asarray(tokens, dtype=np.float32).transpose(1,0,2),
            np.asarray(static, dtype=np.float32), np.asarray(base, dtype=np.float32))


@dataclass
class Trace:
    name: str
    replica: int
    temperature: int
    features: np.ndarray
    static: np.ndarray
    labels: np.ndarray


def load_dataset(root: Path, rows, temperatures, replicas, frames, groups):
    def load(row):
        result = []
        idx = np.asarray(row["backbone"])
        with h5py.File(root/row["file"], "r") as file:
            domain = md_group(file)
            for temperature in temperatures:
                for replica in replicas:
                    trace = domain[str(temperature)][str(replica)]
                    if trace["coords"].attrs.get("unit") != "Angstrom":
                        raise ValueError("unexpected coordinate unit")
                    n = min(frames, len(trace["coords"]))
                    raw = trace["coords"][:n].astype(np.float32)
                    xyz = raw[:,idx,:]*.1
                    features, static, base = make_geometry(xyz, groups)
                    loss = classify_dssp(trace["dssp"][:n])
                    result.append(Trace(row["system"], replica, temperature, features, static,
                                        np.column_stack((base, loss)).astype(np.float32)))
        return result

    with ThreadPoolExecutor(max_workers=8) as pool:
        return [t for bundle in pool.map(load, rows) for t in bundle]
