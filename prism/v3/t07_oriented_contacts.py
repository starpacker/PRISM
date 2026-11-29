"""Atom-addressed directional contacts for native T07 representation probes."""

import numpy as np


def pack_target(history, size):
    history = np.asarray(history)
    if not 0 < size <= np.iinfo(np.uint16).max or not np.isfinite(history).all() or np.any(
            (history < 0.) | (history > 1.)):
        raise ValueError("T07 needs finite loss fractions at an exact integer capacity")
    counts = np.rint(history.astype(float) * size).astype(np.uint16)
    if not np.array_equal((counts / size).astype(np.float32), history.astype(np.float32)):
        raise ValueError("T07 loss fraction does not represent an integer residue count")
    return counts


def _unit(vector):
    length = np.linalg.norm(vector, axis=-1)
    return vector / np.maximum(length, 1e-12)[..., None], length


def measure(xyz, pairs):
    """Average soft O–N nearness and oriented C–O / N–H alignment."""
    coords, pairs = np.asarray(xyz, dtype=float), np.asarray(pairs, dtype=int)
    if (coords.ndim != 3 or coords.shape[-1] != 3 or pairs.ndim != 2 or pairs.shape[1] != 4
            or len(pairs) == 0 or np.any((pairs < 0) | (pairs >= coords.shape[1]))):
        raise ValueError("directional contact needs explicit (C, O, N, H) atom addresses")
    c, o, n, h = np.moveaxis(coords[:, pairs], 2, 0)
    acceptor, _ = _unit(o-c)
    donor, _ = _unit(h-n)
    h_to_o, _ = _unit(o-h)
    _, separation = _unit(n-o)
    d = 1. / (1. + np.exp(np.clip((separation-.35)/.045, -60., 60.)))
    d_dot = np.clip(np.sum(donor*h_to_o, axis=-1), 0., 1.)
    a_dot = np.clip(np.sum(-acceptor*h_to_o, axis=-1), 0., 1.)
    return d.mean(axis=1), (d * d_dot * a_dot).mean(axis=1)


def bond_validity(xyz, pairs):
    coords = np.asarray(xyz)[:, np.asarray(pairs)]
    lengths = np.stack((np.linalg.norm(coords[..., 1, :] - coords[..., 0, :], axis=-1),
                        np.linalg.norm(coords[..., 3, :] - coords[..., 2, :], axis=-1)), axis=-1)
    return ((lengths >= .05) & (lengths <= .22)).all(axis=(1, 2))


def bind(reference, atom_map, chains, region, *, helix):
    """Choose O–N pairs by distance, with a distance-matched partner substitution."""
    groups = set(region)
    ordered = []
    donors = [(i, s) for i, s in enumerate(atom_map) if "N" in s and "H" in s]
    for i, a in enumerate(atom_map):
        if "C" not in a or "O" not in a:
            continue
        for j, b in donors:
            inside_a, inside_b = i in groups, j in groups
            if not (inside_a or inside_b) or (chains[i] == chains[j] and abs(i-j) < 3):
                continue
            ids = (a["C"], a["O"], b["N"], b["H"])
            length = float(np.linalg.norm(reference[ids[1]] - reference[ids[2]]))
            preferred = (inside_a and inside_b and chains[i] == chains[j] and j-i == 4) if helix else (inside_a != inside_b)
            ordered.append((not preferred, length, i, j, ids))
    available = sorted(ordered)
    pairs, change, used = [], [], set()
    for _, length, i, j, ids in available:
        if length > .48 or i in {a[0] for a in used} or j in {a[1] for a in used}:
            continue
        candidates = [(abs(d-length), a, b, alt) for _, d, a, b, alt in available
                      if (a,b) != (i,j) and (a,b) not in used and (
                          (i in groups and a == i and b not in groups) or
                          (j in groups and b == j and a not in groups))]
        if candidates:
            _, a, b, alt = min(candidates)
            pairs.append(ids)
            change.append(alt)
            used.update(((i,j), (a,b)))
            if len(pairs) == 3:
                break
    return pairs, change
