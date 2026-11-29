"""Place physical peer feedback and short angular memory on the same dwell state."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from prism.v2.relational_dynamics import chart, inverse, wrap
from prism.v3 import angular_censor, angular_dwell, angular_phase


FAST_DECAY = np.exp2(-.1 / .2)


def settings(model):
    return dict(age_cap=model["age_cap"], decay=model["decay"])


def initialize(history, model, extra):
    history = np.asarray(history, dtype=float)
    dwell = angular_censor.initialize(history, signed=model["signed"], **settings(model))
    if extra is None:
        extra = np.zeros(len(history))
        for movement in np.abs(wrap(np.diff(history, axis=1))).T:
            extra += (1. - FAST_DECAY) * (movement - extra)
    return np.column_stack((dwell, extra))


def advance(state, theta, following_peer, model):
    theta = np.asarray(theta)
    dwell = angular_censor.advance(state[:, :3], theta, **settings(model))
    extra = state[:, 3]
    if following_peer is None:
        extra = extra + (1. - FAST_DECAY) * (np.abs(wrap(theta - state[:, 0])) - extra)
    else:
        extra = following_peer
    return np.column_stack((dwell, extra))


def _peer_offset(kind, value, anchors):
    offset = chart(kind, value) - chart(kind, anchors)
    return wrap(offset) if kind == "torsion" else offset


def _extra(kind, state, anchors):
    value = state[:, 3]
    return value - state[:, 2] if kind is None else _peer_offset(kind, value, anchors)


def _feedback_design(state, extra, scale):
    core = angular_phase.physical_states(state[:, 0])[:, None] == np.arange(4)
    x = np.tanh(extra / scale)
    interaction = np.column_stack((x, x*x, x*(state[:, 1] < 0)))
    return np.column_stack((core, (core[:, :, None] * interaction[:, None, :]).reshape(len(x), -1)))


def _peer_design(kind, state, anchors, theta):
    offset = np.clip(_peer_offset(kind, state[:, 3], anchors), -8., 8.)
    current = state[:, 0]
    delta = wrap(theta - current)
    moved = angular_phase.physical_states(current) != angular_phase.physical_states(theta)
    return np.column_stack((np.ones(len(current)), offset, np.tanh(offset), np.sin(current),
                            np.cos(current), state[:, 2], np.log1p(np.abs(state[:, 1])), moved,
                            np.sin(delta), np.abs(delta)))


def fit(kind, state, static, family, anchors, theta, peer, base):
    """Learn only physical transition likelihoods, using baseline departure as an offset."""
    extra = _extra(kind, state, anchors)
    scale = max(float(np.quantile(np.abs(extra), .75)), .02)
    inputs, _ = angular_censor.history_features(state[:, :3], static, family, legacy_cap=base["legacy_cap"])
    base_logit = logit(np.clip(base["hazard"].predict_proba(inputs)[:, 1], 1e-8, 1. - 1e-8))
    design = _feedback_design(state, extra, scale)
    label = angular_phase.physical_states(state[:, 0]) != angular_phase.physical_states(theta)
    penalty = .001

    def objective(weight):
        z = base_logit + design @ weight
        loss = np.mean(np.logaddexp(0., z) - label*z) + .5*penalty*np.sum(weight*weight)
        gradient = design.T @ (expit(z) - label) / len(z) + penalty*weight
        return loss, gradient

    model = minimize(objective, np.zeros(design.shape[1]), method="L-BFGS-B", jac=True,
                     options={"ftol": 1e-11, "maxiter": 100})
    if not model.success:
        raise RuntimeError(f"dwell-feedback fit failed: {model.message}")
    out = dict(scale=scale, hazard_coef=model.x.tolist())
    if kind is not None:
        x = _peer_design(kind, state, anchors, theta)
        target = chart(kind, peer) - chart(kind, state[:, 3])
        if kind == "torsion":
            target = wrap(target)
        weight = np.linalg.solve(x.T@x/len(x) + .002*np.eye(x.shape[1]), x.T@target/len(x))
        sigma = np.sqrt(np.mean((target - x@weight)**2))
        out.update(peer_coef=weight.tolist(), peer_sigma=float(max(sigma, 1e-8)))
    return out


def generate(base, params, kind, state, static, family, draws, peer_noise, *, anchors, strength):
    """Joint free paths from exactly four physical scalars and static mapping context."""
    state = np.asarray(state, dtype=float)
    draws = np.asarray(draws, dtype=float)
    if (state.ndim != 2 or state.shape[1] != 4 or draws.ndim != 4 or draws.shape[0] != len(state)
            or draws.shape[-1] != 3 or np.shape(peer_noise) != draws.shape[:-1]
            or not np.isfinite(state).all() or not np.isfinite(draws).all()
            or np.any((draws < 0.) | (draws >= 1.)) or not np.isfinite(peer_noise).all()
            or not np.isfinite(strength) or strength < 0.
            or (kind is not None and np.shape(anchors) != (len(state),))):
        raise ValueError("invalid four-scalar dwell state or physical innovations")
    windows, samples, steps, _ = draws.shape
    ensemble = np.repeat(state, samples, axis=0)
    static, family = np.repeat(static, samples, axis=0), np.repeat(family, samples)
    anchors = None if kind is None else np.repeat(anchors, samples)
    u = draws.reshape(windows*samples, steps, 3)
    e = np.asarray(peer_noise).reshape(windows*samples, steps)
    paths = np.empty((windows*samples, steps, 1+bool(kind)))
    for lead in range(steps):
        x, legacy = angular_censor.history_features(ensemble[:, :3], static, family, legacy_cap=base["legacy_cap"])
        old = ensemble[:, 0]
        current = angular_phase.physical_states(old)
        hazard = base["hazard"].predict_proba(x)[:, 1]
        if strength:
            design = _feedback_design(ensemble, _extra(kind, ensemble, anchors), params["scale"])
            hazard = expit(logit(np.clip(hazard, 1e-8, 1.-1e-8)) + strength*(design @ params["hazard_coef"]))
        select = u[:, lead, 0]
        moves = select < hazard
        state_id = current.copy()
        if np.any(moves):
            conditional = base["destination"].predict_proba(legacy[moves])
            p = angular_dwell.transition_probabilities(current[moves], np.ones(moves.sum()), conditional)
            cdf = np.cumsum(p, axis=1)
            cdf[:, -1] = 1.
            state_id[moves] = np.sum((select[moves]/hazard[moves])[:, None] >= cdf, axis=1)
        theta = angular_phase.emit_angles(base["emission"], family, old, state_id, u[:, lead, 1], u[:, lead, 2])
        following_peer = None
        if kind is not None:
            x = _peer_design(kind, ensemble, anchors, theta)
            updated = chart(kind, ensemble[:, 3]) + x @ params["peer_coef"] + params["peer_sigma"]*e[:, lead]
            if kind != "torsion":
                ref = chart(kind, anchors)
                updated = np.clip(updated, ref-8., ref+8.)
            following_peer = inverse(kind, updated)
            paths[:, lead, 1] = following_peer
        ensemble = advance(ensemble, theta, following_peer, base)
        paths[:, lead, 0] = theta
    return paths.reshape(windows, samples, steps, -1)
