"""Integer native-contact partitions and an equal-width temporal comparator."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import linear_sum_assignment

from prism.v3.q3_free_dynamics import _cell
from prism.v3.q3_partition_memory import initialize


ROLES = ("boundary", "long", "swap")


def native_edges(reference):
    left, right = np.triu_indices(len(reference), 4)
    lengths = np.linalg.norm(reference[left] - reference[right], axis=-1)
    take = lengths < .8
    return np.column_stack((left[take], right[take])), lengths[take]


def subgroups(pairs, lengths):
    n = len(lengths) // 4
    if n == 0 or len(lengths) > np.iinfo(np.uint16).max:
        raise ValueError("contact graph cannot support two nonempty integer subgroups")
    separation = pairs[:, 1] - pairs[:, 0]
    boundary = np.argsort(-lengths, kind="stable")[:n]
    distant = np.lexsort((-lengths, -separation))[:n]
    candidates = np.setdiff1d(np.arange(len(lengths)), distant)
    _, assigned = linear_sum_assignment(np.abs(lengths[distant, None] - lengths[None, candidates]))
    return {a: np.sort(v) for a, v in zip(ROLES, (boundary, distant, candidates[assigned]), strict=True)}


def project(ca, pairs, groups):
    states = np.linalg.norm(ca[:, pairs[:, 0]] - ca[:, pairs[:, 1]], axis=-1) < .8
    return states.sum(axis=-1), {a: states[:, g].sum(axis=-1) for a, g in groups.items()}


def time_state(history, edges, half):
    history = np.asarray(history)
    if history.shape[-1] < 2 or not 0 < edges <= np.iinfo(np.uint16).max:
        raise ValueError("integer temporal state requires a valid contact lattice and two target frames")
    prefix = np.broadcast_to(history[..., None] / edges, (*history.shape, 2))
    cached = initialize(prefix, 1., half)[..., :2].copy()
    return history[..., [-1, -2]].astype(np.uint16), cached


def time_features(counts, means, edges):
    target, prev = np.moveaxis(counts / edges, -1, 0)
    return np.stack((target, means[..., 0] - target, means[..., 1] - target,
                     np.broadcast_to(np.log(edges), target.shape), prev - target), axis=-1)


def fit_time(traces, width, half, recursions, *, ridge=.001, pooling=32):
    rows, response, states = [], [], []
    for total, edges in traces:
        for phase, depth in enumerate(recursions):
            if len(total) < width + depth + 1 + phase:
                continue
            windows = sliding_window_view(total, width + depth + 1)[phase::len(recursions)]
            counts, moments = time_state(windows[:, :-1], edges, half)
            rows.append(time_features(counts, moments, edges))
            response.append((windows[:, -1] - counts[:, 0].astype(int)) / edges)
            states.append(np.stack((moments[:, 0], counts[:, 0] / edges), axis=-1))
    x, y, q = np.concatenate(rows), np.concatenate(response), np.concatenate(states)
    center, scale = x.mean(0), np.maximum(x.std(0), 1e-8)
    design = (x-center)/scale
    offset = y.mean()
    beta = np.linalg.solve(design.T @ design + len(x)*ridge*np.eye(design.shape[-1]), design.T @ (y-offset))
    e = y - offset - design @ beta
    variance = np.mean(e**2)
    levels = np.unique(np.quantile(q[:, 1], [.1, .3, .5, .7, .9]))
    trends = np.unique(np.quantile(abs(q[:, 0] - q[:, 1]), [.25, .5, .75]))
    hits, sums = (np.zeros((len(levels)+1, len(trends)+1)) for _ in range(2))
    cell = _cell(q, levels, trends)
    np.add.at(hits, cell, 1.)
    np.add.at(sums, cell, e**2)
    sigma = np.sqrt((sums + pooling*variance)/(hits + pooling) + 1e-12)
    return dict(width=width, half=list(half), offset=float(offset), center=center.tolist(), scale=scale.tolist(),
                coef=beta.tolist(), levels=levels.tolist(), trends=trends.tolist(), sigma=sigma.tolist(), count=len(y))


def time_paths(model, history, edges, noise):
    counts, means = time_state(history, edges, model["half"])
    counts = np.broadcast_to(counts[:, None], (*noise.shape[:2], 2)).copy()
    means = np.broadcast_to(means[:, None], (*noise.shape[:2], 2)).copy()
    coef, center, scale, sigma = (np.asarray(model[k]) for k in ("coef", "center", "scale", "sigma"))
    rate = -np.expm1(-np.log(2.) / np.asarray(model["half"]))
    paths = np.empty(noise.shape, dtype=np.uint16)
    for t, draw in enumerate(np.moveaxis(noise, -1, 0)):
        q = counts[..., 0] / edges
        features = (time_features(counts, means, edges)-center)/scale
        cells = _cell(np.stack((means[..., 0], q), axis=-1), model["levels"], model["trends"])
        next_q = q + features @ coef + model["offset"] + sigma[cells] * draw
        next_count = np.clip(np.rint(next_q*edges), 0, edges).astype(np.uint16)
        counts[..., 1], counts[..., 0] = counts[..., 0], next_count
        means += rate * (next_count[..., None]/edges - means)
        paths[..., t] = next_count
    return paths
