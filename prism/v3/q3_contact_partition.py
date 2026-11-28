"""Exact additive Q3 layouts with a bounded, executable contact subgroup."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from prism.v3.q3_fourth_state import _prepare, initialize, update
from prism.v3.q3_free_dynamics import _cell


ROLE = "contact_partition"
PARTITIONS = ("boundary", "hub")


def bind_partitions(centers, pairs, cutoff):
    """Offer two small PDB-defined edge sets plus reference-matched disjoint swaps."""
    centers, pairs = np.asarray(centers), np.asarray(pairs, dtype=int)
    edges = len(pairs)
    if edges < 4 or pairs.shape != (edges, 2) or len(np.unique(pairs, axis=0)) != edges:
        raise ValueError("partition candidates require at least four distinct addressed edges")
    endpoints = centers[pairs]
    distance = np.linalg.norm(endpoints[:, 0] - endpoints[:, 1], axis=-1)
    hub = centers[np.bincount(pairs.ravel(), minlength=len(centers)).argmax()]
    proximity = np.linalg.norm(endpoints.mean(axis=1) - hub, axis=-1)
    result = {}
    for role, ranking in zip(PARTITIONS, (abs(distance - cutoff), proximity), strict=True):
        chosen = np.argsort(ranking, kind="stable")[:edges // 4]
        candidates = np.setdiff1d(np.arange(edges), chosen)
        cost = abs(distance[chosen, None] - distance[None, candidates])
        _, swap = linear_sum_assignment(cost)
        result[role] = {"native": chosen.tolist(), "swap": candidates[swap].tolist()}
    return result


def concentration(total, subgroup, edges, selected):
    """Excess subgroup contacts over uniform allocation, in whole-network units."""
    return (np.asarray(subgroup) - np.asarray(total) * (selected / edges)) / edges


def generate_partition(model, prefix, edges, selected, subgroup, noise):
    """Return total and subgroup counts with the other count obtained by subtraction."""
    prefix, subgroup, noise = map(np.asarray, (prefix, subgroup, noise))
    if (not 0 < selected < edges <= np.iinfo(np.uint16).max or prefix.ndim != 2
            or prefix.shape[-1] != model["width"] or noise.ndim != 4 or noise.shape[-1] != 2
            or subgroup.shape != (len(prefix),) or len(prefix) != len(noise) or model["action"] != ROLE):
        raise ValueError("incorrect prefix, partition capacity or innovation shape")
    count = np.rint(prefix[:, -1] * edges)
    if (not np.isfinite(prefix).all() or np.any((prefix < 0) | (prefix > 1))
            or np.any(subgroup != np.rint(subgroup)) or np.any((subgroup < 0) | (subgroup > selected))
            or np.any((count - subgroup < 0) | (count - subgroup > edges - selected))):
        raise ValueError("initial contact counts violate additive support")
    dt, half, medium = (model[k] for k in ("dt", "half", "medium"))
    extra = concentration(count, subgroup, edges, selected)
    state = np.broadcast_to(initialize(prefix, ROLE, dt, half, medium, extra)[:, None, :],
                            (*noise.shape[:2], 4)).copy()
    names = "center", "scale", "coef", "offset", "conditional_noise"
    center, scale, coef, offset, spread = (np.asarray(model[k]) for k in names)
    total_path = np.empty(noise.shape[:3], dtype=np.uint16)
    subgroup_path = np.empty_like(total_path)
    clipped = 0
    for lead in range(noise.shape[2]):
        features = (_prepare(state, edges, ROLE) - center) / scale
        drift = np.einsum("...i,ij->...j", features, coef) + offset
        cells = _cell(state[..., :3], model["level_edges"], model["trend_edges"])
        innovation = np.einsum("...ij,...j->...i", spread[cells], noise[:, :, lead])
        proposed = state[..., 2:] + drift + innovation
        if not np.isfinite(proposed).all():
            raise FloatingPointError("contact partition produced nonfinite coordinates")
        total = np.clip(np.rint(proposed[..., 0] * edges), 0, edges).astype(int)
        desired = np.rint(proposed[..., 1] * edges + total * (selected / edges))
        group = np.clip(desired, np.maximum(0, total - (edges - selected)), np.minimum(total, selected))
        clipped += np.count_nonzero(group != desired)
        state = update(state, total / edges, ROLE, dt, half, medium, concentration(total, group, edges, selected))
        total_path[..., lead], subgroup_path[..., lead] = total, group
    return total_path, subgroup_path, int(clipped)
