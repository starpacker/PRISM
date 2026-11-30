"""Matched-nativeness signatures and a between-minus-within replica statistic (H4).

All functions are pure. Inputs are C-alpha coordinates in nm, a native edge list,
and Q-bin edges. Nothing here reads data or outcomes.
"""

from itertools import combinations

import numpy as np


def residue_incidence(edges, n_residues, min_edges=3):
    """Residue x edge incidence (row-normalized) for residues with enough native edges."""
    inc = np.zeros((n_residues, len(edges)))
    inc[edges[:, 0], np.arange(len(edges))] = 1.
    inc[edges[:, 1], np.arange(len(edges))] = 1.
    count = inc.sum(1)
    keep = np.flatnonzero(count >= min_edges)
    return keep, inc[keep] / count[keep, None]


def formed(ca, edges, native_lengths, tolerant=False):
    d = np.linalg.norm(ca[:, edges[:, 0]] - ca[:, edges[:, 1]], axis=-1)
    return d < (1.2 * native_lengths if tolerant else .8)


def frame_observables(states, edges, incidence):
    """Q, residual vector r_i = q_i - Q, and surviving contact order per frame."""
    states = states.astype(float)
    q = states.mean(1)
    qi = states @ incidence.T
    sep = (edges[:, 1] - edges[:, 0]).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        co = (states @ sep) / states.sum(1) / sep.mean()
    return q, qi - q[:, None], co


def bin_aggregates(q, residual, co, q_edges, classes=None):
    """Per bin: frame count, mean Q, mean residual vector, mean CO, mean residual per SS class."""
    out = []
    which = np.digitize(q, q_edges) - 1
    for b in range(len(q_edges) - 1):
        take = which == b
        n = int(take.sum())
        row = dict(bin=b, n=n)
        if n:
            row.update(mean_q=float(q[take].mean()), residual=residual[take].mean(0),
                       co=float(np.nanmean(co[take])))
            if classes is not None:
                for name, mask in classes.items():
                    row[name] = float(residual[take][:, mask].mean()) if mask.any() else None
        out.append(row)
    return out


def _pair_means(sig_a, sig_b):
    def dist(x, y):
        return float(np.mean((x - y) ** 2))
    within_a = np.mean([dist(x, y) for x, y in combinations(sig_a, 2)])
    within_b = np.mean([dist(x, y) for x, y in combinations(sig_b, 2)])
    between = np.mean([dist(x, y) for x in sig_a for y in sig_b])
    return between, within_a, within_b


def between_minus_within(sig_a, sig_b):
    """D = mean cross distance - average of the two within-group means. E[D]=0 under exchangeability of means."""
    sig_a, sig_b = np.asarray(sig_a), np.asarray(sig_b)
    if len(sig_a) < 2 or len(sig_b) < 2:
        raise ValueError("each temperature needs at least two replica signatures")
    between, wa, wb = _pair_means(sig_a, sig_b)
    noise = .5 * (wa + wb)
    return dict(D=between - noise, between=between, within_a=wa, within_b=wb,
                R=(between - noise) / noise if noise > 0 else None)


def permutation_p(sig_a, sig_b):
    """Exact one-sided permutation p for D over all group-size-preserving relabelings."""
    pooled = np.concatenate([sig_a, sig_b])
    n, k = len(pooled), len(sig_a)
    observed = between_minus_within(sig_a, sig_b)["D"]
    stats = []
    for idx in combinations(range(n), k):
        rest = [i for i in range(n) if i not in idx]
        stats.append(between_minus_within(pooled[list(idx)], pooled[rest])["D"])
    stats = np.asarray(stats)
    return float(np.mean(stats >= observed - 1e-15)), len(stats)


def choose_cell(frame_counts, min_frames, min_replicas):
    """frame_counts: {temperature: (n_replicas, n_bins) int}. Coverage-only cell rule."""
    temps = list(frame_counts)
    n_bins = frame_counts[temps[0]].shape[1]
    best, best_key = None, None
    for b in range(n_bins):
        ok = [frame_counts[t][:, b] >= min_frames for t in temps]
        if any(o.sum() < min_replicas for o in ok):
            continue
        floor = min(int(frame_counts[t][o, b].min()) for t, o in zip(temps, ok))
        key = (floor, b)
        if best_key is None or key > best_key:
            best, best_key = b, key
    return best


def eligible_bins(frame_counts, min_frames, min_replicas):
    temps = list(frame_counts)
    n_bins = frame_counts[temps[0]].shape[1]
    return [b for b in range(n_bins)
            if all((frame_counts[t][:, b] >= min_frames).sum() >= min_replicas for t in temps)]


def bootstrap_mean(values, draws=10000, seed=20261130):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (draws, len(values)))].mean(1)
    return float(values.mean()), [float(np.quantile(means, .025)), float(np.quantile(means, .975))]
