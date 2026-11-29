"""Keep a causal 21-frame mobility feature in a three-scalar angular state."""

import numpy as np

from prism.v3 import angular_censor as censor
from prism.v3.angular_dwell import transition_probabilities
from prism.v3.angular_phase import emit_angles, physical_states


def initialize(history, *, mode, age_cap, decay):
    if mode not in ("rolling", "ema", "dispersion"):
        raise ValueError(f"unknown angular mobility mode {mode!r}")
    state = censor.initialize(history, age_cap=age_cap, decay=decay, signed=True)
    if mode == "dispersion":
        state[:, 2] = np.clip(1. - np.hypot(np.sin(history).mean(1), np.cos(history).mean(1)), 0., 1.)
    return state


def advance(state, angle, *, mode, age_cap, decay):
    updated = censor.advance(state, angle, age_cap=age_cap, decay=decay)
    if mode != "rolling":
        updated[:, 2] = state[:, 2]
    return updated


def sample_paths(model, history, static, family, draws, *, mode):
    if mode == "rolling":
        return censor.sample_paths(model, history, static, family, draws)
    draws = np.asarray(draws, dtype=float)
    if (draws.ndim != 4 or draws.shape[0] != len(history) or draws.shape[-1] != 3
            or np.any((draws < 0.) | (draws >= 1.)) or not np.isfinite(draws).all()):
        raise ValueError("expected three finite valid uniforms for each physical step")
    windows, samples, steps, _ = draws.shape
    settings = dict(mode=mode, age_cap=model["age_cap"], decay=model["decay"])
    ensemble = np.repeat(initialize(history, **settings), samples, axis=0)
    static = np.repeat(static, samples, axis=0)
    family = np.repeat(family, samples)
    uniforms = draws.reshape(windows * samples, steps, 3)
    paths = np.empty((windows * samples, steps))
    for lead in range(steps):
        x, legacy = censor.history_features(ensemble, static, family, legacy_cap=model["legacy_cap"])
        old = ensemble[:, 0]
        current = physical_states(old)
        hazard = model["hazard"].predict_proba(x)[:, 1]
        select = uniforms[:, lead, 0]
        moves = select < hazard
        destination = current.copy()
        if np.any(moves):
            conditional = model["destination"].predict_proba(legacy[moves])
            probabilities = transition_probabilities(current[moves], np.ones(moves.sum()), conditional)
            cdf = np.cumsum(probabilities, axis=1)
            cdf[:, -1] = 1.
            destination[moves] = np.sum((select[moves] / hazard[moves])[:, None] >= cdf, axis=1)
        theta = emit_angles(model["emission"], family, old, destination, uniforms[:, lead, 1], uniforms[:, lead, 2])
        ensemble = advance(ensemble, theta, **settings)
        paths[:, lead] = theta
    return paths.reshape(windows, samples, steps)
