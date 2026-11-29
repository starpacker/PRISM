"""Bounded additive T07 count layouts with a 24-byte alternative."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from prism.v3.q3_partition_memory import joint_values, validate_counts


def partition(size):
    """Bind terminal and interior scopes with equal cardinality and no common residues."""
    if size < 3:
        raise ValueError("T07 spatial layout requires a region of at least three residues")
    width = max(1, size//4)
    ends = (0,) if size == 3 else tuple((*range(width), *range(size-width, size)))
    start = (size-len(ends))//2
    middle = tuple(range(start, start+len(ends)))
    return ends, middle


def event_probability(counts, size):
    """Read the exact original terminal event on integer loss paths."""
    inside = 4*np.asarray(counts, dtype=int) >= size
    return sliding_window_view(inside, 3, axis=-1).all(-1).any(-1).mean(-1)


def _init(values, alpha, index):
    mean = values[..., 0, index].copy()
    for part in np.moveaxis(values[..., 1:, index], -1, 0):
        mean += alpha*(part-mean)
    return np.concatenate((values[..., -1, :], mean[..., None]), axis=-1)


def _features(state, size, index):
    delta = state[..., 2]-state[..., index]
    x = np.concatenate((state[..., :2], delta[..., None], np.full((*delta.shape, 1), np.log(size))), axis=-1)
    return x, delta


def _cells(q, delta, edges, activity):
    return np.searchsorted(edges, q, side="right"), np.searchsorted(activity, abs(delta), side="right")


def fit_compact(traces, *, moment, dt, half, width, ridge=.001, pooling=32, recursions=(0, 1, 4, 12, 24, 48)):
    index = {"target": 0, "subgroup": 1}[moment]
    alpha = -np.expm1(-np.log(2.)*dt/half)
    designs, responses = [], []
    for q, g, size, capacity in traces:
        q, g = np.asarray(q), np.asarray(g)
        validate_counts(q, g, size, capacity)
        trajectory = joint_values(q, g, size, capacity)
        for phase, depth in enumerate(recursions):
            window = width+depth+1
            if len(q) < window+phase:
                continue
            packets = sliding_window_view(trajectory, window, axis=0)[phase::len(recursions)].swapaxes(1, 2)
            state = _init(packets[:, :-1], alpha, index)
            designs.append(_features(state, size, index)[0])
            responses.append(packets[:, -1]-state[:, :2])
    x, y = np.concatenate(designs), np.concatenate(responses)
    center, scale, offset = x.mean(0), np.maximum(x.std(0), 1e-8), y.mean(0)
    z = (x-center)/scale
    coef = np.linalg.solve(z.T@z+len(x)*ridge*np.eye(z.shape[1]), z.T@(y-offset))
    error = y-offset-z@coef
    pooled = error.T@error/len(error)
    cuts = np.unique(np.quantile(x[:, 0], [.1, .3, .5, .7, .9]))
    activity = np.unique(np.quantile(abs(x[:, 2]), [.25, .5, .75]))
    cells = _cells(x[:, 0], x[:, 2], cuts, activity)
    dims = len(cuts)+1, len(activity)+1
    n = np.zeros(dims)
    cov = np.zeros((*dims, 2, 2))
    np.add.at(n, cells, 1)
    np.add.at(cov, cells, error[:, :, None]*error[:, None, :])
    spread = (cov+pooling*pooled)/(n+pooling)[..., None, None]+np.eye(2)*1e-12
    return dict(moment=moment, index=index, alpha=float(alpha), width=width, center=center.tolist(), scale=scale.tolist(),
                coef=coef.tolist(), offset=offset.tolist(), noise=np.linalg.cholesky(spread).tolist(), cuts=cuts.tolist(),
                activity=activity.tolist(), transitions=len(x))


def rollout_compact(model, total, subgroup, size, capacity, innovations):
    total, subgroup, innovations = map(np.asarray, (total, subgroup, innovations))
    validate_counts(total, subgroup, size, capacity)
    if (total.ndim != 2 or total.shape[-1] != model["width"] or innovations.ndim != 4
            or innovations.shape[0] != len(total) or innovations.shape[-1] != 2):
        raise ValueError("invalid initial T07 count history or innovations")
    index, alpha = model["index"], model["alpha"]
    initial = _init(joint_values(total, subgroup, size, capacity), alpha, index)
    state = np.broadcast_to(initial[:, None], (*innovations.shape[:2], 3)).copy()
    center, scale, coef, offset, noise = (np.asarray(model[key]) for key in ("center", "scale", "coef", "offset", "noise"))
    target = np.empty(innovations.shape[:3], dtype=np.uint16)
    local = np.empty_like(target)
    for lead in range(innovations.shape[2]):
        x, delta = _features(state, size, index)
        drift = np.einsum("...i,ij->...j", (x-center)/scale, coef)+offset
        spread = noise[_cells(state[..., 0], delta, model["cuts"], model["activity"])]
        proposal = state[..., :2]+drift+np.einsum("...ij,...j->...i", spread, innovations[:, :, lead])
        if not np.isfinite(proposal).all():
            raise FloatingPointError("nonfinite proposed T07 loss count")
        q = np.clip(np.rint(proposal[..., 0]*size), 0, size).astype(int)
        g = np.clip(np.rint(proposal[..., 1]*size+q*(capacity/size)), np.maximum(0, q-(size-capacity)), np.minimum(q, capacity))
        target[..., lead], local[..., lead] = q, g
        now = joint_values(q, g, size, capacity)
        state[..., 2] += alpha*(now[..., index]-state[..., 2])
        state[..., :2] = now
    return target, local
