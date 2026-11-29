"""Physical Q3 subgroup proposals anchored to a named residue."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from prism.v3.q3_proposer import candidate_bank as previous_bank


ROLES = ("boundary", "toggling", "local_mobile", "local_predictive", "local_swap")


def incremental_scores(total, patches):
    """Estimate a patch's additional one-step information within the legal prefix."""
    total, patches = np.asarray(total, dtype=float), np.asarray(patches, dtype=float)
    if total.ndim != 1 or patches.ndim != 2 or len(total) != len(patches) or len(total) < 8:
        raise ValueError("local Q3 ranking requires at least eight matched prefix samples")
    change = np.diff(total)
    state = np.column_stack((np.ones(len(change) - 1), total[1:-1], change[:-1]))
    responses = np.column_stack((change[1:], np.diff(patches, axis=0)[:-1]))
    split = len(state) * 2 // 3
    coefficient, *_ = np.linalg.lstsq(state[:split], responses[:split], rcond=None)
    residuals = responses - state @ coefficient
    y, signals = residuals[:, 0], residuals[:, 1:]
    fit_y, fit_z = y[:split], signals[:split]
    strength = .1 * (fit_y @ fit_y) + 1e-12
    effect = fit_y @ fit_z / (np.square(fit_z).sum(0) + strength)
    residual = y[split:, None]
    return np.mean(np.square(residual) - np.square(residual - signals[split:] * effect), axis=0)


def candidate_bank(static, observed, edges, cutoff):
    """Generate equal-capacity patches using only the authorized coordinates."""
    static, observed, edges = np.asarray(static), np.asarray(observed), np.asarray(edges, dtype=int)
    original, _ = previous_bank(static, observed, edges, cutoff)
    size = len(edges) // 4
    endpoints = np.unique(edges)
    points = static[edges]
    midpoints = points.mean(axis=1)
    separation = np.linalg.norm(points[:, 0] - points[:, 1], axis=1)
    radius = np.linalg.norm(static[endpoints, None] - midpoints, axis=-1)
    nearby = np.argsort(radius, axis=1, kind="stable")[:, :size]
    bin_states = np.linalg.norm(observed[:, edges[:, 0]] - observed[:, edges[:, 1]], axis=-1) < cutoff
    toggles = np.abs(np.diff(bin_states.astype(float), axis=0)).mean(axis=0)[nearby].mean(axis=1)
    static_margin = abs(separation[nearby] - cutoff).mean(axis=1)
    total = bin_states.mean(axis=1)
    enrichments = (bin_states[:, nearby].sum(axis=-1) - size * total[:, None]) / len(edges)
    gain = incremental_scores(total, enrichments)
    active = np.lexsort((endpoints, static_margin, -toggles))[0]
    predicted = np.lexsort((endpoints, static_margin, -toggles, -gain))[0]
    predictive = np.sort(nearby[predicted])
    remainder = np.setdiff1d(np.arange(len(edges)), predictive)
    _, replaced = linear_sum_assignment(abs(separation[predictive, None] - separation[None, remainder]))
    choices = dict(boundary=original["boundary"], toggling=original["toggling"],
                   local_mobile=np.sort(nearby[active]).tolist(), local_predictive=predictive.tolist(),
                   local_swap=np.sort(remainder[replaced]).tolist())
    detail = dict(anchors={"local_mobile": int(endpoints[active]), "local_predictive": int(endpoints[predicted])},
                  patches=len(endpoints), distinct_patches=len(np.unique(np.sort(nearby, axis=1), axis=0)),
                  prefix_gain=float(gain[predicted]),
                  swap_distance_error_nm=float(abs(separation[predictive] - separation[remainder[replaced]]).mean()))
    return choices, detail
