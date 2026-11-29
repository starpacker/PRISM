"""Losslessly store the original single-subgroup Q3 state in 20 dynamic bytes."""

import numpy as np

from prism.v3 import q3_partition_memory as original
from prism.v3.q3_free_dynamics import _cell


def initialize(total, group, edges, selected, dt, half):
    total, group = np.asarray(total), np.asarray(group)
    original.validate_counts(total, group, edges, selected)
    state = original.initialize(original.joint_values(total, group, edges, selected), dt, half)
    counts = np.stack((total[..., -1], group[..., -1]), axis=-1).astype(np.uint16)
    return counts, state[..., :2].copy()


def rollout(model, total, group, edges, selected, noise):
    total, group, noise = map(np.asarray, (total, group, noise))
    if (total.ndim != 2 or total.shape[-1] != model["width"] or noise.ndim != 4 or noise.shape[-1] != 2
            or noise.shape[0] != len(total) or not np.isfinite(noise).all()):
        raise ValueError("invalid compact Q3 prefix or innovations")
    counts, means = initialize(total, group, edges, selected, model["dt"], model["half"])
    counts = np.broadcast_to(counts[:, None], (*noise.shape[:2], 2)).copy()
    means = np.broadcast_to(means[:, None], (*noise.shape[:2], 2)).copy()
    alpha = -np.expm1(-np.log(2.) * model["dt"] / np.asarray(model["half"]))
    center, scale, coef, offset, spread = (np.asarray(model[k]) for k in (
        "center", "scale", "coef", "offset", "conditional_noise"))
    total_path = np.empty(noise.shape[:3], dtype=np.uint16)
    group_path = np.empty_like(total_path)
    clips = 0
    for lead, draw in enumerate(np.moveaxis(noise, 2, 0)):
        values = original.joint_values(counts[..., 0], counts[..., 1], edges, selected)
        state = np.concatenate((means, values), axis=-1)
        # The normalized current values and feature array are temporary.
        x = (original.features(state, edges)-center)/scale
        cells = _cell(state[..., (0, 2)], model["level_edges"], model["trend_edges"])
        drift = np.einsum("...i,ij->...j", x, coef) + offset
        influence = np.einsum("...ij,...j->...i", spread[cells], draw)
        proposal = values + drift + influence
        if not np.isfinite(proposal).all():
            raise FloatingPointError("compact Q3 generated invalid coordinates")
        next_total = np.clip(np.rint(proposal[..., 0]*edges), 0, edges).astype(int)
        desired = np.rint(proposal[..., 1]*edges + next_total*(selected/edges))
        next_group = np.clip(desired, np.maximum(0, next_total-(edges-selected)), np.minimum(next_total, selected))
        clips += np.count_nonzero(next_group != desired)
        moment_values = original.joint_values(next_total, next_group, edges, selected)
        means += alpha * (moment_values - means)
        counts[..., 0], counts[..., 1] = next_total, next_group
        total_path[..., lead], group_path[..., lead] = next_total, next_group
    return total_path, group_path, int(clips)
