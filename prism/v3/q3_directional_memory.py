"""Q3 split memory with separate upward and downward relaxation rates."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from prism.v3 import q3_partition_memory as original
from prism.v3.q3_free_dynamics import _cell


def _rates(dt, half):
    half = np.asarray(half, dtype=float)
    if half.shape != (2, 2) or not np.isfinite(half).all() or np.any(half <= 0) or not np.isfinite(dt) or dt <= 0:
        raise ValueError("each Q3 coordinate needs two positive, finite half-lives and a positive time step")
    return -np.expm1(-np.log(2.)*dt/half)


def _advance(state, value, rates):
    delta = value - state[..., :2]
    alpha = np.where(delta >= 0., rates[:, 0], rates[:, 1])
    return np.concatenate((state[..., :2] + alpha*delta, value), axis=-1)


def initialize(values, dt, half):
    """Return [memory(q), memory(g), q, g] using only the observed values."""
    values = np.asarray(values, dtype=float)
    if values.ndim < 2 or not values.shape[-2] or values.shape[-1] != 2 or not np.isfinite(values).all():
        raise ValueError("directional Q3 memory needs finite paired prefix values")
    rates = _rates(dt, half)
    first = values[..., 0, :]
    state = np.concatenate((first, first), axis=-1)
    for value in np.moveaxis(values[..., 1:, :], -2, 0):
        state = _advance(state, value, rates)
    return state


def fit_directional(traces, *, width, dt, half, ridge=.001, pooling=32, recursions=(0, 1, 4, 12, 24, 48)):
    """Fit the original pooled drift and covariance model with a different causal filter."""
    half = np.asarray(half, dtype=float)
    _rates(dt, half)
    if np.array_equal(half[:, 0], half[:, 1]):
        return original.fit_partition_memory(traces, width=width, dt=dt, half=half[:, 0], ridge=ridge,
                                             pooling=pooling, recursions=recursions)
    rows, response, states = [], [], []
    for total, group, edges, selected in traces:
        total, group = np.asarray(total), np.asarray(group)
        original.validate_counts(total, group, edges, selected)
        values = original.joint_values(total, group, edges, selected)
        for phase, depth in enumerate(recursions):
            span = width+depth+1
            if len(values) < span+phase:
                continue
            windows = sliding_window_view(values, span, axis=0)[phase::len(recursions)].swapaxes(1, 2)
            state = initialize(windows[:, :-1], dt, half)
            rows.append(original.features(state, edges))
            states.append(state[:, (0, 2)])
            response.append(windows[:, -1] - state[:, 2:])
    x, y, q_state = np.concatenate(rows), np.concatenate(response), np.concatenate(states)
    center, scale, offset = x.mean(0), np.maximum(x.std(0), 1e-8), y.mean(0)
    design = (x-center)/scale
    coefficients = np.linalg.solve(design.T@design + len(x)*ridge*np.eye(x.shape[1]), design.T@(y-offset))
    errors = y-offset-design@coefficients
    covariance = errors.T@errors/len(x)
    cuts = np.unique(np.quantile(q_state[:, 1], [.1, .3, .5, .7, .9]))
    trends = np.unique(np.quantile(abs(q_state[:, 0]-q_state[:, 1]), [.25, .5, .75]))
    cells = _cell(q_state, cuts, trends)
    shape = len(cuts)+1, len(trends)+1
    counts, sums = np.zeros(shape), np.zeros((*shape, 2, 2))
    np.add.at(counts, cells, 1)
    np.add.at(sums, cells, errors[:, :, None]*errors[:, None, :])
    spread = (sums+pooling*covariance)/(counts+pooling)[..., None, None] + np.eye(2)*1e-12
    return dict(width=width, dt=dt, half=half.tolist(), count=len(x), center=center.tolist(), scale=scale.tolist(),
                coef=coefficients.tolist(), offset=offset.tolist(), conditional_noise=np.linalg.cholesky(spread).tolist(),
                level_edges=cuts.tolist(), trend_edges=trends.tolist())


def rollout_directional(model, total, group, edges, selected, noise):
    if np.ndim(model["half"]) == 1:
        return original.rollout(model, total, group, edges, selected, noise)
    total, group, noise = map(np.asarray, (total, group, noise))
    if (total.ndim != 2 or total.shape[-1] != model["width"] or noise.ndim != 4 or noise.shape[-1] != 2
            or len(total) != len(noise) or not np.isfinite(noise).all()):
        raise ValueError("invalid directional Q3 prefix or innovations")
    original.validate_counts(total, group, edges, selected)
    rates = _rates(model["dt"], model["half"])
    seen = initialize(original.joint_values(total, group, edges, selected), model["dt"], model["half"])
    state = np.broadcast_to(seen[:, None], (*noise.shape[:2], 4)).copy()
    center, scale, coef, offset, spread = (np.asarray(model[k]) for k in (
        "center", "scale", "coef", "offset", "conditional_noise"))
    total_path, subgroup_path = [np.empty(noise.shape[:3], dtype=np.uint16) for _ in range(2)]
    clips = 0
    for step, innovation in enumerate(np.moveaxis(noise, 2, 0)):
        x = (original.features(state, edges)-center)/scale
        cells = _cell(state[..., (0, 2)], model["level_edges"], model["trend_edges"])
        drift = np.einsum("...i,ij->...j", x, coef) + offset
        stochastic = np.einsum("...ij,...j->...i", spread[cells], innovation)
        proposal = state[..., 2:] + drift + stochastic
        if not np.isfinite(proposal).all():
            raise FloatingPointError("directional memory produced nonfinite contact coordinates")
        q = np.clip(np.rint(proposal[..., 0]*edges), 0, edges).astype(int)
        desired = np.rint(proposal[..., 1]*edges+q*(selected/edges))
        g = np.clip(desired, np.maximum(0, q-(edges-selected)), np.minimum(q, selected))
        clips += np.count_nonzero(g != desired)
        state = _advance(state, original.joint_values(q, g, edges, selected), rates)
        total_path[..., step], subgroup_path[..., step] = q, g
    return total_path, subgroup_path, int(clips)
