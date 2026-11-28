"""Four-scalar additive contact dynamics with one memory per physical coordinate."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from prism.v3.q3_contact_partition import concentration
from prism.v3.q3_free_dynamics import _cell


def advance(state, value, dt, half):
    alpha = -np.expm1(-np.log(2.) * dt / np.asarray(half))
    means = state[..., :2] + alpha * (value - state[..., :2])
    return np.concatenate((means, value), axis=-1)


def initialize(pairs, dt, half):
    """Initialize [EMA(q), EMA(g), q, g] from an oldest-to-latest joint prefix."""
    pairs, half = np.asarray(pairs, dtype=float), np.asarray(half, dtype=float)
    if (pairs.ndim < 2 or not pairs.shape[-2] or pairs.shape[-1] != 2 or not np.isfinite(pairs).all()
            or half.shape != (2,) or not np.isfinite(half).all() or (half <= 0).any()
            or not np.isfinite(dt) or dt <= 0):
        raise ValueError("joint memory needs two finite series and positive physical time constants")
    first = pairs[..., 0, :]
    state = np.concatenate((first, first), axis=-1)
    for values in np.moveaxis(pairs[..., 1:, :], -2, 0):
        state = advance(state, values, dt, half)
    return state


def features(state, edges):
    q, g = state[..., 2], state[..., 3]
    return np.stack((q, state[..., 0]-q, state[..., 1]-g, np.broadcast_to(np.log(edges), q.shape), g), axis=-1)


def joint_values(total, group, edges, selected):
    return np.stack((np.asarray(total)/edges, concentration(total, group, edges, selected)), axis=-1)


def validate_counts(total, group, edges, selected):
    if (not 0 < selected < edges <= np.iinfo(np.uint16).max or total.shape != group.shape
            or not np.isfinite(total).all() or not np.isfinite(group).all()
            or np.any(total != np.rint(total)) or np.any(group != np.rint(group))
            or np.any((group < 0) | (group > selected))):
        raise ValueError("invalid counts or partition capacity")
    rest = total.astype(int) - group
    if np.any((rest < 0) | (rest > edges - selected)):
        raise ValueError("complement contact counts exceed capacity")


def fit_partition_memory(traces, *, width, dt, half, ridge=.001, pooling=32, recursions=(0, 1, 4, 12, 24, 48)):
    rows, response, states = [], [], []
    for total, group, edges, selected in traces:
        total, group = np.asarray(total), np.asarray(group)
        validate_counts(total, group, edges, selected)
        values = joint_values(total, group, edges, selected)
        for phase, depth in enumerate(recursions):
            size = width + depth + 1
            if len(values) < size + phase:
                continue
            windows = sliding_window_view(values, size, axis=0)[phase::len(recursions)].swapaxes(1, 2)
            state = initialize(windows[:, :-1], dt, half)
            states.append(state[:, (0, 2)])
            rows.append(features(state, edges))
            response.append(windows[:, -1] - state[:, 2:])
    x, y, q_state = np.concatenate(rows), np.concatenate(response), np.concatenate(states)
    center, scale, offset = x.mean(0), np.maximum(x.std(0), 1e-8), y.mean(0)
    design = (x-center)/scale
    coefficients = np.linalg.solve(design.T@design + len(x)*ridge*np.eye(x.shape[1]), design.T@(y-offset))
    errors = y-offset-design@coefficients
    cov = errors.T@errors/len(x)
    cuts = np.unique(np.quantile(q_state[:, 1], [.1, .3, .5, .7, .9]))
    trends = np.unique(np.quantile(abs(q_state[:, 0]-q_state[:, 1]), [.25, .5, .75]))
    cells = _cell(q_state, cuts, trends)
    size = len(cuts)+1, len(trends)+1
    counts, sums = np.zeros(size), np.zeros((*size, 2, 2))
    np.add.at(counts, cells, 1)
    np.add.at(sums, cells, errors[:, :, None]*errors[:, None, :])
    spread = (sums+pooling*cov)/(counts+pooling)[..., None, None] + np.eye(2)*1e-12
    return dict(width=width, dt=dt, half=list(half), count=len(x), center=center.tolist(), scale=scale.tolist(),
                coef=coefficients.tolist(), offset=offset.tolist(), conditional_noise=np.linalg.cholesky(spread).tolist(),
                level_edges=cuts.tolist(), trend_edges=trends.tolist())


def rollout(model, total, group, edges, selected, noise, *, forget_group=False):
    total, group, noise = map(np.asarray, (total, group, noise))
    if (total.ndim != 2 or total.shape[-1] != model["width"] or noise.ndim != 4 or noise.shape[-1] != 2
            or len(total) != len(noise)):
        raise ValueError("invalid joint initial observation or innovations")
    validate_counts(total, group, edges, selected)
    dt, half = model["dt"], model["half"]
    observed = initialize(joint_values(total, group, edges, selected), dt, half)
    state = np.broadcast_to(observed[:, None], (*noise.shape[:2], 4)).copy()
    center, scale, coef, offset, spread = (np.asarray(model[k]) for k in (
        "center", "scale", "coef", "offset", "conditional_noise"))
    total_path = np.empty(noise.shape[:3], dtype=np.uint16)
    group_path = np.empty_like(total_path)
    clips = 0
    for step in range(noise.shape[2]):
        if forget_group:
            state[..., 1] = state[..., 3]
        x = (features(state, edges)-center)/scale
        cells = _cell(state[..., (0, 2)], model["level_edges"], model["trend_edges"])
        drift = np.einsum("...i,ij->...j", x, coef) + offset
        influence = np.einsum("...ij,...j->...i", spread[cells], noise[:, :, step])
        next_values = state[..., 2:] + drift + influence
        if not np.isfinite(next_values).all():
            raise FloatingPointError("partition memory generated invalid coordinates")
        current_total = np.clip(np.rint(next_values[..., 0]*edges), 0, edges).astype(int)
        proposal = np.rint(next_values[..., 1]*edges + current_total*(selected/edges))
        current_group = np.clip(proposal, np.maximum(0, current_total-(edges-selected)), np.minimum(current_total, selected))
        clips += np.count_nonzero(current_group != proposal)
        state = advance(state, joint_values(current_total, current_group, edges, selected), dt, half)
        total_path[..., step], group_path[..., step] = current_total, current_group
    return total_path, group_path, int(clips)
