"""Executable mass-weighted partitions of the native global gyration observable."""

import numpy as np


def components(xyz, mass, mask):
    xyz, mass, mask = np.asarray(xyz, dtype=float), np.asarray(mass, dtype=float), np.asarray(mask, dtype=bool)
    if (xyz.ndim != 3 or xyz.shape[1:] != (len(mass), 3) or mask.shape != mass.shape
            or not mask.any() or mask.all() or not np.isfinite(xyz).all()
            or not np.isfinite(mass).all() or np.any(mass <= 0.)):
        raise ValueError("shape partition needs two nonempty regions with finite positive masses")
    weights = mass / mass.sum()
    fraction = weights[mask].sum()
    center_a = np.average(xyz[:, mask], axis=1, weights=mass[mask])
    center_b = np.average(xyz[:, ~mask], axis=1, weights=mass[~mask])
    internal_a = np.einsum("tnd,n->t", np.square(xyz[:, mask] - center_a[:, None]), weights[mask])
    internal_b = np.einsum("tnd,n->t", np.square(xyz[:, ~mask] - center_b[:, None]), weights[~mask])
    between = fraction * (1. - fraction) * np.square(center_a - center_b).sum(axis=-1)
    return internal_a + internal_b, between


def _balanced(order, mass):
    cumulative = np.cumsum(mass[order])[:-1]
    length = np.argmin(abs(cumulative - mass.sum() / 2.)) + 1
    return np.sort(order[:length])


def bind(reference, mass, residues):
    """Bind sequence and static principal-axis halves and a shifted control."""
    reference, mass, residues = map(np.asarray, (reference, mass, residues))
    if (reference.shape != (len(mass), 3) or residues.shape != mass.shape or not np.isfinite(reference).all()
            or not np.isfinite(mass).all() or np.any(mass <= 0.)):
        raise ValueError("shape binding requires one static position, mass and residue per atom")
    _, ids = np.unique(residues, return_inverse=True)
    sizes = np.bincount(ids, weights=mass)
    if len(sizes) < 4:
        raise ValueError("shape partition requires at least four residues")
    centers = np.stack([np.bincount(ids, weights=mass * reference[:, i]) / sizes for i in range(3)], axis=1)
    centered = centers - np.average(centers, axis=0, weights=sizes)
    _, vectors = np.linalg.eigh((centered.T * sizes) @ centered)
    coordinate = centered @ vectors[:, -1]
    if coordinate[np.abs(coordinate).argmax()] < 0.:
        coordinate *= -1.
    n = len(sizes)
    geometry = _balanced(np.argsort(coordinate, kind="stable"), sizes)
    modular = [np.sort((geometry + k) % n) for k in range(1, n)]
    good = [x for x in modular if 0 < len(np.setdiff1d(x, geometry)) and len(np.intersect1d(x, geometry)) > 0]
    desired = sizes[geometry].sum()
    swap = min(good, key=lambda x: (abs(len(np.intersect1d(x, geometry)) / len(geometry) - .5),
                                    abs(sizes[x].sum() - desired))) if good else modular[0]
    return {a: np.isin(ids, region) for a, region in (
        ("geometry", geometry), ("sequence", _balanced(np.arange(n), sizes)), ("shift", swap))}


def time_layouts(history, dt):
    history = np.asarray(history)
    if history.ndim != 2 or history.shape[1] < 4 or not np.isfinite(history).all():
        raise ValueError("gyration probe needs a finite authorized history")
    increments = np.diff(history, axis=1)
    last, smooth = history[:, -1], history[:, 0].copy()
    rate = -np.expm1(-np.log(2.) * dt / .6)
    for value in history[:, 1:].T:
        smooth += rate * (value - smooth)
    return dict(h3=history[:, -3:], h4=history[:, -4:], full=history,
                moments=np.column_stack((last, increments[:, -1], smooth, np.sqrt(np.square(increments).mean(axis=1)))))
