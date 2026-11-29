"""Exact integer contact histories and physical subgroup memories at 32 bytes."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import linear_sum_assignment

from prism.v3.q3_free_dynamics import _cell


def bind_bundle(first, margin, activity):
    """Add a disjoint high-activity group and a distance-matched alternative."""
    first, margin, activity = np.asarray(first, dtype=int), np.asarray(margin), np.asarray(activity)
    remaining = np.setdiff1d(np.arange(len(margin)), first)
    if (len(first) == 0 or len(remaining) < 2 * len(first) or len(np.unique(first)) != len(first)
            or np.any((first < 0) | (first >= len(margin))) or activity.shape != margin.shape):
        raise ValueError("Q3 bundle needs three disjoint equal-capacity address sets")
    order = np.lexsort((remaining, abs(margin[remaining]), -activity[remaining]))
    second = np.sort(remaining[order[:len(first)]])
    candidates = np.setdiff1d(remaining, second)
    _, swap = linear_sum_assignment(abs(margin[second, None] - margin[candidates]))
    return dict(second=second.tolist(), swap=np.sort(candidates[swap]).tolist())


def validate(total, groups, edges, caps):
    if (not 0 < edges <= np.iinfo(np.uint16).max or len(caps) > 2 or (caps <= 0).any() or caps.sum() >= edges
            or groups.shape != (*total.shape, len(caps)) or np.any(groups != np.rint(groups))
            or np.any(total != np.rint(total)) or not np.isfinite(total).all() or not np.isfinite(groups).all()
            or np.any((groups < 0) | (groups > caps))):
        raise ValueError("invalid physical contact counts or subgroup capacities")
    rest = total.astype(int) - groups.sum(axis=-1, dtype=int)
    if np.any((rest < 0) | (rest > edges - caps.sum())):
        raise ValueError("complement count outside physical capacity")


def project_groups(total, desired, edges, caps):
    """Closest integer subgroup counts subject to the additive contact simplex."""
    caps = np.asarray(caps)
    clipped = np.clip(desired, 0, caps)
    if len(caps) == 0:
        return clipped
    lower = np.maximum(0, total - (edges - caps.sum()))
    if len(caps) == 1:
        return np.clip(clipped, lower[..., None], total[..., None])
    actual = clipped.sum(axis=-1)
    assigned = np.clip(actual, lower, total)
    first = np.rint((assigned + desired[..., 0] - desired[..., 1]) / 2.)
    first = np.clip(first, np.maximum(0, assigned - caps[1]), np.minimum(caps[0], assigned))
    projected = np.stack((first, assigned - first), axis=-1)
    return np.where((assigned != actual)[..., None], projected, clipped)


def _values(total, groups, edges, caps):
    q = total / edges
    return np.concatenate((q[..., None], (groups - q[..., None] * caps) / edges), axis=-1)


def _memory_values(values):
    extra = np.broadcast_to(values[..., :1], (*values.shape[:-1], 3 - values.shape[-1]))
    return np.concatenate((values, extra), axis=-1)


def _rates(dt, half):
    half = np.asarray(half, dtype=float)
    if half.shape != (3,) or np.any(half <= 0) or not np.isfinite(half).all() or not np.isfinite(dt) or dt <= 0:
        raise ValueError("three positive contact memory time scales are required")
    return -np.expm1(-np.log(2.) * dt / half)


def initialize(total, groups, edges, caps, dt, half):
    total, groups, caps = np.asarray(total), np.asarray(groups), np.asarray(caps, dtype=int)
    validate(total, groups, edges, caps)
    width = 4 - len(caps)
    if total.ndim == 0 or total.shape[-1] < width:
        raise ValueError("contact prefix is shorter than retained exact history")
    history = _memory_values(_values(total, groups, edges, caps))
    rates = _rates(dt, half)
    moments = history[..., 0, :].copy()
    for observation in np.moveaxis(history[..., 1:, :], -2, 0):
        moments += rates * (observation - moments)
    retained = np.concatenate((total[..., -width:][..., ::-1], groups[..., -1, :]), axis=-1)
    return retained.astype(np.uint16), moments


def features(counts, moments, edges, caps):
    width = 4 - len(caps)
    values = _values(counts[..., 0], counts[..., width:], edges, caps)
    lag = (counts[..., 1:width].astype(float) - counts[..., :1]) / edges
    size = np.broadcast_to(np.log(edges), (*values.shape[:-1], 1))
    return np.concatenate((values, lag, moments - _memory_values(values), size), axis=-1)


def fit(traces, *, width, dt, half, noise_scale, ridge, pooling, recursions):
    rows, response, levels = [], [], []
    for total, group, edges, caps in traces:
        caps = np.asarray(caps, dtype=int)
        total, group = np.asarray(total), np.asarray(group)
        validate(total, group, edges, caps)
        for phase, depth in enumerate(recursions):
            span = width + depth + 1
            if len(total) < span + phase:
                continue
            history = sliding_window_view(total, span)[phase::len(recursions)]
            sub = sliding_window_view(group, span, axis=0)[phase::len(recursions)].swapaxes(1, 2)
            counts, moments = initialize(history[:, :-1], sub[:, :-1], edges, caps, dt, half)
            current = _values(counts[:, 0], counts[:, 4-len(caps):], edges, caps)
            response.append(_values(history[:, -1], sub[:, -1], edges, caps) - current)
            rows.append(features(counts, moments, edges, caps))
            levels.append(np.stack((moments[:, 0], current[:, 0]), axis=-1))
    x, y, levels = np.concatenate(rows), np.concatenate(response), np.concatenate(levels)
    center, scale, offset = x.mean(0), np.maximum(x.std(0), 1e-8), y.mean(0)
    design = (x - center) / scale
    coef = np.linalg.solve(design.T @ design + len(x) * ridge * np.eye(x.shape[1]), design.T @ (y - offset))
    residual = y - offset - design @ coef
    cov = residual.T @ residual / len(x)
    cuts = np.unique(np.quantile(levels[:, 1], [.1, .3, .5, .7, .9]))
    slopes = np.unique(np.quantile(abs(levels[:, 0]-levels[:, 1]), [.25, .5, .75]))
    cells = _cell(levels, cuts, slopes)
    shape = len(cuts) + 1, len(slopes) + 1
    counts, sums = np.zeros(shape), np.zeros((*shape, *cov.shape))
    np.add.at(counts, cells, 1.)
    np.add.at(sums, cells, residual[:, :, None] * residual[:, None, :])
    covariances = (sums + pooling * cov) / (counts + pooling)[..., None, None] + np.eye(len(cov)) * 1e-12
    spread = np.linalg.cholesky(covariances)
    subgroup = np.arange(1, len(cov))
    spread[..., subgroup, subgroup] *= noise_scale
    return dict(width=width, dt=dt, half=list(half), coef=coef.tolist(), center=center.tolist(), scale=scale.tolist(),
                spread=spread.tolist(), offset=offset.tolist(), levels=cuts.tolist(), trends=slopes.tolist(),
                transitions=len(x), dimensions=len(cov), state_bytes=32)


def rollout(model, total, group, edges, caps, noise):
    total, group, caps, noise = np.asarray(total), np.asarray(group), np.asarray(caps, dtype=int), np.asarray(noise)
    if (total.ndim != 2 or total.shape[-1] != model["width"] or noise.ndim != 4
            or noise.shape[0] != len(total) or noise.shape[-1] != len(caps) + 1 or not np.isfinite(noise).all()):
        raise ValueError("invalid packed contact observation or innovations")
    counts, moments = initialize(total, group, edges, caps, model["dt"], model["half"])
    shape = noise.shape[:2]
    counts = np.broadcast_to(counts[:, None], (*shape, 4)).copy()
    moments = np.broadcast_to(moments[:, None], (*shape, 3)).copy()
    rates = _rates(model["dt"], model["half"])
    center, scale, coef, offset, spread = (np.asarray(model[k]) for k in ("center", "scale", "coef", "offset", "spread"))
    path = np.empty(noise.shape, dtype=np.uint16)
    width = 4 - len(caps)
    clips = 0
    for lead, draw in enumerate(np.moveaxis(noise, 2, 0)):
        current = _values(counts[..., 0], counts[..., width:], edges, caps)
        design = (features(counts, moments, edges, caps) - center) / scale
        level = np.stack((moments[..., 0], current[..., 0]), axis=-1)
        cells = _cell(level, model["levels"], model["trends"])
        drift = np.einsum("...i,ij->...j", design, coef) + offset
        error = np.einsum("...ij,...j->...i", spread[cells], draw)
        proposal = current + drift + error
        if not np.isfinite(proposal).all():
            raise FloatingPointError("packed contact rollout generated an invalid proposal")
        main = np.clip(np.rint(proposal[..., 0] * edges), 0, edges)
        desired = np.rint(proposal[..., 1:] * edges + (main / edges)[..., None] * caps)
        sub = project_groups(main, desired, edges, caps)
        clips += np.count_nonzero(np.any(desired != sub, axis=-1))
        moments += rates * (_memory_values(_values(main, sub, edges, caps)) - moments)
        counts[..., 1:width] = counts[..., :width-1]
        counts[..., 0], counts[..., width:] = main, sub
        path[:, :, lead, 0], path[:, :, lead, 1:] = main, sub
    return path, int(clips)
