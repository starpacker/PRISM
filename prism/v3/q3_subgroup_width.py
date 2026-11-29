"""Vary a named contact partition's width at constant deployed state size."""

import numpy as np
from scipy.optimize import linear_sum_assignment


DIVISORS = (8, 4, 2)
CHOICES = tuple(f"{family}_{width}" for family in ("boundary", "toggling") for width in DIVISORS) + ("adaptive",)
ROLES = (*CHOICES, "swap")


def bind(static, observed, edges, cutoff):
    static, observed, edges = np.asarray(static), np.asarray(observed), np.asarray(edges, dtype=int)
    if (observed.ndim != 3 or observed.shape[1:] != static.shape or len(observed) < 2
            or edges.ndim != 2 or edges.shape[1] != 2 or len(edges) < 4
            or not np.isfinite(static).all() or not np.isfinite(observed).all()):
        raise ValueError("subgroup width requires finite addressed structure and prefix")
    i, j = edges.T
    lengths = np.linalg.norm(static[i] - static[j], axis=-1)
    margin = np.abs(lengths - cutoff)
    past = np.linalg.norm(observed[:, i] - observed[:, j], axis=-1)
    occupied = past < cutoff
    movement = np.count_nonzero(occupied[1:] != occupied[:-1], axis=0)
    boundary = np.argsort(margin, kind="stable")
    switching = np.lexsort((margin, -movement))
    n = len(edges)
    roles = {f"{name}_{width}": np.sort(order[:max(1, n // width)])
             for name, order in (("boundary", boundary), ("toggling", switching)) for width in DIVISORS}
    share = 0.
    size = n // 4
    if movement.sum():
        cumulative = np.cumsum(movement[switching]) / movement.sum()
        size = np.clip(np.searchsorted(cumulative, .60) + 1, max(1, n // 8), n // 2)
        share = cumulative[n // 4 - 1]
    active = np.sort(switching[:size])
    complement = np.setdiff1d(np.arange(n), active)
    _, matched = linear_sum_assignment(np.abs(lengths[active, None] - lengths[None, complement]))
    roles.update(adaptive=active, swap=np.sort(complement[matched]))
    context = np.array([np.log(n), margin.mean(), occupied.mean(), occupied.mean(1).std(),
                        movement.mean() / (len(observed) - 1), np.count_nonzero(movement) / n,
                        float(share), size / n])
    return roles, context


def fit_ranker(features, risks, ridge):
    features, risks = np.asarray(features), np.asarray(risks)
    center = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 1e-8)
    x = (features - center) / scale
    relative = risks - risks.mean(axis=1, keepdims=True)
    offset = relative.mean(axis=0)
    penalty = len(x) * ridge * np.eye(x.shape[1])
    coefficient = np.linalg.solve(x.T @ x + penalty, x.T @ (relative - offset))
    return dict(center=center.tolist(), scale=scale.tolist(), offset=offset.tolist(), coefficient=coefficient.tolist())


def ranks(model, features):
    x = np.clip((np.asarray(features) - model["center"]) / model["scale"], -4., 4.)
    return x @ model["coefficient"] + model["offset"]
