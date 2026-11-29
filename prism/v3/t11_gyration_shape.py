"""Mass-weighted physical shape variables for a fixed gyration readout."""

import numpy as np


def measure(xyz, mass):
    """Return sqrt(trace) and relative anisotropy of the gyration tensor."""
    xyz, mass = np.asarray(xyz, dtype=float), np.asarray(mass, dtype=float)
    if (xyz.ndim != 3 or xyz.shape[1:] != (len(mass), 3) or len(mass) == 0
            or not np.isfinite(xyz).all() or not np.isfinite(mass).all() or np.any(mass <= 0.)):
        raise ValueError("shape measurement requires finite positions with positive atom masses")
    weights = mass / mass.sum()
    centered = xyz - np.einsum("tnd,n->td", xyz, weights)[:, None]
    tensor = np.einsum("tni,tnj,n->tij", centered, centered, weights)
    trace = np.trace(tensor, axis1=-2, axis2=-1)
    anisotropy = 1.5 * np.divide(np.square(tensor).sum(axis=(1, 2)), np.square(trace),
                               out=np.full_like(trace, 1. / 3.), where=trace > 0.) - .5
    return np.sqrt(trace), np.clip(anisotropy, 0., 1.)


def outer_partition(reference, mass, residue):
    """Select whole residues far from the reference center, to half the mass."""
    reference, mass, residue = map(np.asarray, (reference, mass, residue))
    if (reference.shape != (len(mass), 3) or residue.shape != mass.shape
            or not np.isfinite(reference).all() or not np.isfinite(mass).all() or (mass <= 0.).any()):
        raise ValueError("invalid static shape partition")
    _, ids = np.unique(residue, return_inverse=True)
    totals = np.bincount(ids, weights=mass)
    if len(totals) < 2:
        raise ValueError("shape partition needs two nonempty residue supports")
    centers = np.array([np.bincount(ids, weights=mass * coord) / totals for coord in reference.T]).T
    center = np.average(centers, axis=0, weights=totals)
    order = np.argsort(-np.linalg.norm(centers - center, axis=1), kind="stable")
    length = np.argmin(np.abs(np.cumsum(totals[order])[:-1] - totals.sum() / 2.)) + 1
    return np.isin(ids, order[:length])


def shape_coordinate(value):
    value = np.clip(value, 1e-5, 1. - 1e-5)
    return np.log(value) - np.log1p(-value)
