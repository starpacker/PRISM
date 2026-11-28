"""Explicit pair observables for the existing reference Q3 contact tasks."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import expit, ndtr


@dataclass(frozen=True)
class ContactContext:
    operator: str
    actual: tuple
    swap: tuple


ROLES = ("native_margin", "native_soft", "extra_margin")


def contact_values(centers, pairs, *, cutoff, operator):
    """Evaluate a fixed list of pair addresses on observed residue mass centers."""
    edges = np.asarray(pairs, dtype=int)
    if (edges.ndim != 2 or edges.shape[1] != 2 or len(edges) == 0
            or edges.min() < 0 or edges.max() >= centers.shape[-2]):
        raise ValueError("contact observables need valid residue pair addresses")
    a, b = edges.T
    d = np.linalg.norm(centers[..., a, :] - centers[..., b, :], axis=-1)
    if operator == "hard":
        return np.mean(d < cutoff, axis=-1)
    if operator == "margin":
        return np.mean(d - cutoff, axis=-1)
    if operator == "soft":
        return np.mean(expit((cutoff - d) / .04), axis=-1)
    raise ValueError(f"unknown fixed-pair observable {operator}")


def contact_context(centers, query, *, side, cutoff, separation, max_edges):
    """Construct native-near-threshold and off-network supports from the PDB alone."""
    n = len(centers)
    i, j = np.triu_indices(n, separation)
    edges = np.column_stack((i, j))
    length = np.linalg.norm(centers[i]-centers[j], axis=-1)
    own = (i+j >= n-1) == bool(side)
    native = {tuple(pair) for pair in query}
    sites = np.unique(query)
    primary = np.array([tuple(pair) in native for pair in edges])

    def match(eligible, control):
        choices = np.flatnonzero(eligible)
        swap_options = np.flatnonzero(control)
        keep = min(max_edges, len(choices), len(swap_options))
        if keep < 4:
            return None
        actual = choices[np.argsort(abs(length[choices]-cutoff), kind="stable")[:keep]]
        cost = abs(length[actual, None]-length[swap_options])
        row, other = linear_sum_assignment(cost)
        if not np.array_equal(row, np.arange(keep)):
            raise ValueError("wrong-region matching lost contact terms")
        encode = lambda selection: tuple(tuple(p) for p in edges[selection].tolist())
        return encode(actual), encode(swap_options[other])

    pairs = match(primary, ~own & (length < cutoff))
    result = {}
    if pairs is not None:
        result["native_margin"] = ContactContext("margin", *pairs)
        result["native_soft"] = ContactContext("soft", *pairs)
    nearby = (length >= cutoff) & (length < cutoff + .25)
    touches_query = np.isin(i, sites) | np.isin(j, sites)
    extra = match(own & nearby & touches_query & ~primary, ~own & nearby & ~primary)
    if extra is not None:
        result["extra_margin"] = ContactContext("margin", *extra)
    return result


def _normal_pdf(x):
    return np.exp(-.5*x*x) / np.sqrt(2*np.pi)


def gaussian_crps(mean, scale, observed):
    mean, scale, observed = np.broadcast_arrays(mean, scale, observed)
    if not (scale > 0).all():
        raise ValueError("predictive scales must be positive")
    z = (observed - mean) / scale
    return scale * (z*(2*ndtr(z)-1) + 2*_normal_pdf(z) - 1/np.sqrt(np.pi))


def bounded_gaussian_crps(mean, scale, observed):
    """Score a Gaussian censored at the actual contact-fraction limits."""
    score = gaussian_crps(mean, scale, observed)

    def phi_squared_integral(z):
        return z*ndtr(z)**2 + 2*ndtr(z)*_normal_pdf(z) - ndtr(np.sqrt(2)*z)/np.sqrt(np.pi)

    below = phi_squared_integral(-mean/scale)
    above = phi_squared_integral((mean-1)/scale)
    return np.maximum(score - scale*(below+above), 0.)
