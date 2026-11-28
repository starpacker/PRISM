"""Paired innovations and marginal-preserving controls for angular dynamics."""

import numpy as np
from scipy.special import ndtr


def paired_uniforms(noise, correlation):
    """Turn common standard-normal draws into two sites' uniform innovations."""
    base = np.asarray(noise, dtype=float)
    if (base.ndim != 4 or base.shape[-2:] != (2, 2) or not np.isfinite(base).all()
            or not np.isfinite(correlation) or abs(correlation) >= 1):
        raise ValueError("expected finite [draw, time, site, innovation] noise and |correlation| < 1")
    coupled = base.copy()
    coupled[..., 1, 0] = correlation * base[..., 0, 0] + np.sqrt(1 - correlation**2) * base[..., 1, 0]
    return np.moveaxis(ndtr(coupled), 2, 0)


def shuffled_partner(paths, permutation):
    """Re-pair site B with site A within one initialization window."""
    paths = np.asarray(paths)
    permutation = np.asarray(permutation)
    if paths.ndim != 3 or len(paths) != 2 or permutation.dtype.kind not in "iu":
        raise ValueError("paired paths and an integer permutation are required")
    if not np.array_equal(np.sort(permutation), np.arange(paths.shape[1])):
        raise ValueError("permutation must include every trajectory draw exactly once")
    return np.stack((paths[0], paths[1, permutation]))
