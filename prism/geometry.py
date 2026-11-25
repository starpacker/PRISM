import numpy as np


def whole_coordinates(xyz, box, bonds):
    """Unwrap each bonded component using the box and preserve its root image."""
    if box is None or not np.isfinite(box).all():
        raise ValueError("finite periodic cell is required")
    neighbors = [[] for _ in range(xyz.shape[1])]
    for a, b in bonds:
        neighbors[a].append(b)
        neighbors[b].append(a)
    inverse = np.linalg.inv(box)
    result = xyz.copy()
    visited = set()
    for start in range(xyz.shape[1]):
        if start in visited:
            continue
        queue = [start]
        visited.add(start)
        for a in queue:
            for b in neighbors[a]:
                if b in visited:
                    continue
                fractional = np.einsum("fi,fij->fj", xyz[:, b] - xyz[:, a], inverse)
                fractional -= np.rint(fractional)
                result[:, b] = result[:, a] + np.einsum("fi,fij->fj", fractional, box)
                visited.add(b)
                queue.append(b)
    return result


def residue_centers(xyz, masses, residues):
    starts = np.r_[0, np.flatnonzero(np.diff(residues)) + 1]
    return np.add.reduceat(xyz * masses[:, None], starts, axis=-2) / np.add.reduceat(masses, starts)[:, None]


def radius_of_gyration(xyz, masses):
    center = np.average(xyz, axis=-2, weights=masses)
    return np.sqrt(np.average(np.sum((xyz - center[..., None, :])**2, axis=-1),
                              axis=-1, weights=masses))


def maximum_bond_nm(xyz, bonds):
    return float(np.linalg.norm(xyz[:, bonds[:, 0]] - xyz[:, bonds[:, 1]], axis=-1).max())
