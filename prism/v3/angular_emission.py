"""Condition angular emissions on physical context without adding rollout state."""

import numpy as np

from prism.v2.relational_dynamics import wrap
from prism.v3 import angular_censor as dwell
from prism.v3.angular_dwell import transition_probabilities
from prism.v3.angular_phase import BINS, GAP, STEP, angle_bins, physical_states


def fit_table(base, family, group, current, following, *, groups, strength):
    """Shrink group-specific histograms to the frozen family emission table."""
    if not np.isfinite(strength) or strength <= 0:
        raise ValueError("angular emission shrinkage must be positive")
    counts = np.zeros((groups, *base.shape), dtype=float)
    np.add.at(counts, (group, family, angle_bins(current), physical_states(following), angle_bins(following)), 1.)
    counts = counts + .5 * np.roll(counts, 1, axis=2) + .5 * np.roll(counts, -1, axis=2)
    bin_state = physical_states(-np.pi + STEP * (np.arange(BINS) + .5))
    counts *= bin_state == np.arange(GAP + 1)[:, None]
    total = counts.sum(axis=-1, keepdims=True)
    pooled = (strength * base[None] + np.cumsum(counts, axis=-1)) / (strength + total)
    pooled = np.where(total > 0., pooled, base[None])
    pooled[..., -1] = 1.
    return pooled


def residue_groups(static):
    return np.asarray(static)[:, 6:].argmax(axis=1)


def dwell_groups(state, family, midpoint):
    active = state[:, 2] >= midpoint[family]
    return 2 * active.astype(int) + (state[:, 1] < 0.)


def sample(table, family, group, current, destination, selection, phase):
    cdf = table[group, family, angle_bins(current), destination]
    bucket = np.sum(selection[:, None] >= cdf, axis=1)
    inside = np.clip(phase, 1e-9, 1. - 1e-9)
    return wrap(-np.pi + STEP * (bucket + inside))


def paths(model, table, mode, midpoint, history, static, family, draws):
    if mode == "base":
        return dwell.sample_paths(model, history, static, family, draws)
    if mode not in ("residue", "dwell"):
        raise ValueError(f"unknown angular emission mode {mode!r}")
    draws = np.asarray(draws, dtype=float)
    if (draws.ndim != 4 or draws.shape[0] != len(history) or draws.shape[-1] != 3
            or np.any((draws < 0.) | (draws >= 1.)) or not np.isfinite(draws).all()):
        raise ValueError("expected three finite valid uniforms for each physical step")
    windows, samples, steps, _ = draws.shape
    settings = dict(age_cap=model["age_cap"], decay=model["decay"])
    state = np.repeat(dwell.initialize(history, signed=True, **settings), samples, axis=0)
    static = np.repeat(static, samples, axis=0)
    family = np.repeat(family, samples)
    residues = residue_groups(static) if mode == "residue" else None
    draws = draws.reshape(windows * samples, steps, 3)
    result = np.empty((windows * samples, steps))
    for lead in range(steps):
        x, legacy = dwell.history_features(state, static, family, legacy_cap=model["legacy_cap"])
        current = physical_states(state[:, 0])
        risk = model["hazard"].predict_proba(x)[:, 1]
        draw = draws[:, lead, 0]
        moved = draw < risk
        destination = current.copy()
        if np.any(moved):
            conditional = model["destination"].predict_proba(legacy[moved])
            probabilities = transition_probabilities(current[moved], np.ones(moved.sum()), conditional)
            cdf = np.cumsum(probabilities, axis=1)
            cdf[:, -1] = 1.
            destination[moved] = np.sum((draw[moved] / risk[moved])[:, None] >= cdf, axis=1)
        group = residues if residues is not None else dwell_groups(state, family, midpoint)
        theta = sample(table, family, group, state[:, 0], destination, draws[:, lead, 1], draws[:, lead, 2])
        state = dwell.advance(state, theta, **settings)
        result[:, lead] = theta
    return result.reshape(windows, samples, steps)
