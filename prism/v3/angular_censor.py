"""Represent a left-censored physical residence age in one existing state scalar."""

import numpy as np

from prism.v3 import angular_dwell as dwell
from prism.v3.angular_phase import emit_angles, physical_states


def initialize(history, *, age_cap, decay, signed):
    """Use a negative age when no entry to the initial region was observed."""
    state = dwell.initialize(history, age_cap=age_cap, decay=decay)
    if signed:
        sector = physical_states(np.asarray(history, dtype=float))
        observed_entry = np.any(sector[:, 1:] != sector[:, :-1], axis=1)
        state[~observed_entry, 1] *= -1
    return state


def advance(state, angle, *, age_cap, decay):
    lower_bound = state[:, 1] < 0.
    numeric = state.copy()
    numeric[:, 1] = np.abs(numeric[:, 1])
    updated = dwell.update(numeric, angle, age_cap=age_cap, decay=decay)
    same = physical_states(state[:, 0]) == physical_states(angle)
    updated[lower_bound & same, 1] *= -1.
    return updated


def history_features(state, static, family, *, legacy_cap):
    numeric = state.copy()
    numeric[:, 1] = np.abs(numeric[:, 1])
    x = dwell.features(numeric, static, family)
    legacy = x.copy()
    legacy[:, 3] = np.log1p(np.minimum(numeric[:, 1], legacy_cap))
    return np.column_stack((x, state[:, 1] < 0.)), legacy


def sample_paths(model, history, static, family, draws):
    draws = np.asarray(draws, dtype=float)
    if (draws.ndim != 4 or draws.shape[0] != len(history) or draws.shape[-1] != 3
            or np.any((draws < 0.) | (draws >= 1.)) or not np.isfinite(draws).all()):
        raise ValueError("expected three finite valid uniforms for each physical step")
    windows, samples, steps, _ = draws.shape
    settings = dict(age_cap=model["age_cap"], decay=model["decay"])
    ensemble = np.repeat(initialize(history, signed=model["signed"], **settings), samples, axis=0)
    static, family = np.repeat(static, samples, axis=0), np.repeat(family, samples)
    u = draws.reshape(windows*samples, steps, 3)
    paths = np.empty((windows*samples, steps))
    for lead in range(steps):
        x, legacy = history_features(ensemble, static, family, legacy_cap=model["legacy_cap"])
        old = ensemble[:, 0]
        current = physical_states(old)
        hazard = model["hazard"].predict_proba(x)[:, 1]
        select = u[:, lead, 0]
        moves = select < hazard
        state = current.copy()
        if np.any(moves):
            conditional = model["destination"].predict_proba(legacy[moves])
            p = dwell.transition_probabilities(current[moves], np.ones(moves.sum()), conditional)
            cdf = np.cumsum(p, axis=1)
            cdf[:, -1] = 1.
            state[moves] = np.sum((select[moves]/hazard[moves])[:, None] >= cdf, axis=1)
        theta = emit_angles(model["emission"], family, old, state, u[:, lead, 1], u[:, lead, 2])
        ensemble = advance(ensemble, theta, **settings)
        paths[:, lead] = theta
    return paths.reshape(windows, samples, steps)
