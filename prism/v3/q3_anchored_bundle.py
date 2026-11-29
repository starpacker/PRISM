"""Add a physical residual to the losslessly packed Q3 specialist."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from prism.v3 import q3_compact_control as compact
from prism.v3 import q3_packed_bundle as packed
from prism.v3 import q3_partition_memory as original
from prism.v3.q3_free_dynamics import _cell


def _rate(dt, half):
    if not np.isfinite(half) or half <= 0. or not np.isfinite(dt) or dt <= 0.:
        raise ValueError("positive contact memory half-life and time step needed")
    return -np.expm1(-np.log(2.) * dt / half)


def initialize(base, total, first, second, edges, selected, *, mode, half):
    total, first = np.asarray(total), np.asarray(first)
    counts, means = compact.initialize(total, first, edges, selected, base["dt"], base["half"])
    if mode == "space":
        second = np.asarray(second)
        packed.validate(total, np.stack((first, second), axis=-1), edges, np.array([selected, selected]))
        extra = original.concentration(total, second, edges, selected)
        retained = second[..., -1]
    elif mode == "time":
        if total.shape[-1] < 2:
            raise ValueError("temporal extension requires two or more legal observations")
        extra, retained = total / edges, total[..., -2]
    else:
        raise ValueError(f"unknown Q3 residual layout {mode!r}")
    extra_mean = extra[..., 0].copy()
    rate = _rate(base["dt"], half)
    for value in np.moveaxis(extra[..., 1:], -1, 0):
        extra_mean += rate * (value - extra_mean)
    counts = np.concatenate((counts, retained[..., None].astype(np.uint16)), axis=-1)
    return counts, np.concatenate((means, extra_mean[..., None]), axis=-1)


def _features(counts, means, edges, selected, mode):
    current = original.joint_values(counts[..., 0], counts[..., 1], edges, selected)
    state = np.concatenate((means[..., :2], current), axis=-1)
    if mode == "space":
        extra = original.concentration(counts[..., 0], counts[..., 2], edges, selected)
        additions = np.stack((extra, means[..., 2] - extra), axis=-1)
    else:
        previous = counts[..., 2] / edges
        extra = current[..., 0]
        additions = np.stack((extra - previous, means[..., 2] - extra), axis=-1)
    return state, additions, extra


def _design(features):
    return np.concatenate((features, np.ones((*features.shape[:-1], 1))), axis=-1)


def _ridge(x, y, strength):
    return np.linalg.solve(x.T @ x + len(x) * strength * np.eye(x.shape[1]), x.T @ y)


def fit(base, traces, *, mode, half, recursions, ridge, noise_scale):
    """Predict increments unaccounted for by the same frozen physical base."""
    x_rows, z_rows, target_rows, new_rows = [], [], [], []
    width = base["width"]
    center, scale, coef, offset = (np.asarray(base[k]) for k in ("center", "scale", "coef", "offset"))
    for total, first, second, edges, selected in traces:
        for offset_row, depth in enumerate(recursions):
            span = width + depth + 1
            if len(total) < span + offset_row:
                continue
            frames = slice(offset_row, None, len(recursions))
            t, a = (sliding_window_view(v, span)[frames] for v in (total, first))
            b = None if mode == "time" else sliding_window_view(second, span)[frames]
            counts, means = initialize(base, t[:, :-1], a[:, :-1], None if b is None else b[:, :-1],
                                       edges, selected, mode=mode, half=half)
            state, z, extra = _features(counts, means, edges, selected, mode)
            x = (original.features(state, edges) - center) / scale
            change = original.joint_values(t[:, -1], a[:, -1], edges, selected) - state[:, 2:]
            x_rows.append(x)
            z_rows.append(z)
            target_rows.append(change - (x @ coef + offset))
            if b is not None:
                new_rows.append(original.concentration(t[:, -1], b[:, -1], edges, selected) - extra)
    x, z, target = np.concatenate(x_rows), np.concatenate(z_rows), np.concatenate(target_rows)
    design = _design(x)
    projection = _ridge(design, z, 1e-9)
    residual = z - design @ projection
    spread = np.maximum(residual.std(axis=0), 1e-8)
    residual /= spread
    added = _ridge(residual, target, ridge)
    model = dict(mode=mode, half=half, projection=projection.tolist(), spread=spread.tolist(),
                 added=added.tolist(), transitions=len(x), state_bytes=30)
    if mode == "space":
        third_design = np.column_stack((design, residual))
        y = np.concatenate(new_rows)
        drift = _ridge(third_design, y, ridge)
        other_noise = target - residual @ added
        extra_noise = y - third_design @ drift
        noise_coef = _ridge(other_noise, extra_noise, 1e-8)
        sigma = max(float(np.std(extra_noise - other_noise @ noise_coef)), 1e-8)
        model.update(third=drift.tolist(), noise_coef=noise_coef.tolist(), noise_sigma=sigma * noise_scale)
    return model


def rollout(base, model, total, first, second, edges, selected, noise, *, strength):
    total, noise = np.asarray(total), np.asarray(noise)
    if (total.ndim != 2 or total.shape[-1] != base["width"] or noise.ndim != 4 or noise.shape[-1] != 3
            or noise.shape[0] != len(total) or not np.isfinite(noise).all() or not np.isfinite(strength)):
        raise ValueError("invalid anchored Q3 observation or innovations")
    mode = model["mode"]
    counts, means = initialize(base, total, first, second, edges, selected, mode=mode, half=model["half"])
    obs_shape = (*noise.shape[:2], 3)
    counts = np.broadcast_to(counts[:, None], obs_shape).copy()
    means = np.broadcast_to(means[:, None], obs_shape).copy()
    rates = np.array([_rate(base["dt"], h) for h in (*base["half"], model["half"])])
    center, scale, coef, offset, spread = (np.asarray(base[k]) for k in (
        "center", "scale", "coef", "offset", "conditional_noise"))
    projection, normalizer, added = (np.asarray(model[k]) for k in ("projection", "spread", "added"))
    third = np.asarray(model["third"]) if mode == "space" else None
    targets, groups = (np.empty(noise.shape[:3], dtype=np.uint16) for _ in range(2))
    extras = np.empty_like(targets) if third is not None else None
    for lead, innovation in enumerate(np.moveaxis(noise, 2, 0)):
        state, z, extra = _features(counts, means, edges, selected, mode)
        x = (original.features(state, edges) - center) / scale
        design = _design(x)
        residual = (z - design @ projection) / normalizer
        cells = _cell(state[..., (0, 2)], base["level_edges"], base["trend_edges"])
        drift = np.einsum("...i,ij->...j", x, coef) + offset
        stochastic = np.einsum("...ij,...j->...i", spread[cells], innovation[..., :2])
        proposal = state[..., 2:] + drift + stochastic + strength * (residual @ added)
        if not np.isfinite(proposal).all():
            raise FloatingPointError("nonfinite anchored Q3 physical transition")
        t = np.clip(np.rint(proposal[..., 0]*edges), 0, edges).astype(int)
        desired = np.rint(proposal[..., 1]*edges + t*(selected/edges))
        a = np.clip(desired, np.maximum(0, t-(edges-selected)), np.minimum(t, selected))
        if third is not None:
            third_drift = np.concatenate((design, residual), axis=-1) @ third
            y = extra + third_drift + stochastic @ model["noise_coef"] + model["noise_sigma"] * innovation[..., 2]
            rest = t - a
            b = np.clip(np.rint(y*edges + t*(selected/edges)), np.maximum(0, rest-(edges-2*selected)),
                        np.minimum(selected, rest))
            value = original.concentration(t, b, edges, selected)
            extras[..., lead] = b
        else:
            b = counts[..., 0]
            value = t / edges
        means[..., :2] += rates[:2] * (original.joint_values(t, a, edges, selected) - means[..., :2])
        means[..., 2] += rates[2] * (value - means[..., 2])
        counts[..., 2] = b
        counts[..., 0], counts[..., 1] = t, a
        targets[..., lead], groups[..., lead] = t, a
    return targets, groups, extras
