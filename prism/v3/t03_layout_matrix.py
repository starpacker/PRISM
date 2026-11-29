"""Matched four-scalar stochastic kernels for the T03 layout experiment."""

import numpy as np
from scipy.special import ndtr, softmax
from sklearn.linear_model import LogisticRegression

from prism.v2.relational_dynamics import chart, inverse, wrap
from prism.v3 import angular_phase as angular


def packing_partners(ca, target, tolerance):
    """Find the closest nonlocal Cα and the closest static-distance replacement."""
    ca = np.asarray(ca)
    candidates = np.flatnonzero(np.abs(np.arange(len(ca)) - target) >= 4)
    distance = np.linalg.norm(ca[candidates] - ca[target], axis=1)
    usable = distance > 1e-8
    candidates, distance = candidates[usable], distance[usable]
    order = np.argsort(distance, kind="stable")
    if len(order) == 0:
        return None, None
    primary = int(candidates[order[0]])
    if len(order) == 1 or distance[order[1]] - distance[order[0]] > tolerance:
        return primary, None
    return primary, int(candidates[order[1]])


def _check(state, anchors):
    state, anchors = np.asarray(state, dtype=float), np.asarray(anchors, dtype=float)
    if (state.ndim != 2 or state.shape[1] != 4 or anchors.shape != (len(state), 2)
            or not np.isfinite(state).all() or not np.isfinite(anchors).all()):
        raise ValueError("expected four finite physical slots and two static references per window")
    return state, anchors


def _features(kind, state, anchors):
    theta = state[:, -3:]
    current = theta[:, -1]
    delta = wrap(np.diff(theta, axis=1))
    relative = wrap(current - anchors[:, 0])
    if kind is None:
        extra = wrap(state[:, 0] - theta[:, 0])
        extra = (np.sin(extra), np.cos(extra) - 1)
    else:
        extra = chart(kind, state[:, 0]) - chart(kind, anchors[:, 1])
        extra = ((np.sin(extra), np.cos(extra) - 1) if kind == "torsion"
                 else (np.tanh(extra), np.tanh(extra) ** 2))
    return np.column_stack((np.ones(len(state)), np.sin(current), np.cos(current), np.sin(relative),
                            np.cos(relative), delta, *extra))


def _core_features(design, angles):
    core = angular.physical_states(angles)[:, None] == np.arange(4)
    return np.column_stack((design, core, (core[:, :, None] * design[:, None, 1:]).reshape(len(core), -1)))


def fit(kind, state, anchors, following):
    """Fit from physical steps only. The first slot holds the oldest lag or current peer."""
    state, anchors = _check(state, anchors)
    following = np.asarray(following, dtype=float)
    if following.shape != (len(state), 1 + bool(kind)) or not np.isfinite(following).all():
        raise ValueError("next physical coordinates do not match the layout")
    design = _features(kind, state, anchors)
    displacement = wrap(following[:, 0] - state[:, -1])[:, None]
    if kind is not None:
        peer = chart(kind, following[:, 1]) - chart(kind, state[:, 0])
        displacement = np.column_stack((displacement, wrap(peer) if kind == "torsion" else peer))
    precision = design.T @ design / len(design) + .005 * np.eye(design.shape[1])
    weights = np.linalg.solve(precision, design.T @ displacement / len(design))
    residual = displacement - design @ weights
    covariance = residual.T @ residual / len(residual) + 1e-8 * np.eye(displacement.shape[1])
    states = angular.physical_states(following[:, 0])
    core = LogisticRegression(C=.1, max_iter=500).fit(_core_features(design, state[:, -1]), states)
    if not np.array_equal(core.classes_, np.arange(4)):
        raise ValueError("all physical angular regions require training support")
    emission = angular.train_emissions(np.zeros(len(state), dtype=int), state[:, -1], following[:, 0])
    return dict(weights=weights.tolist(), noise=np.linalg.cholesky(covariance).tolist(),
                core_coef=core.coef_.tolist(), core_bias=core.intercept_.tolist(),
                emission=emission[:1].tolist())


def generate(kernel, model, kind, state, anchors, innovations):
    """Free physical rollout from four f64 slots, with no task or readout argument."""
    state, anchors = _check(state, anchors)
    noise = np.asarray(innovations, dtype=float)
    if (kernel not in ("var", "core") or noise.ndim != 4 or min(noise.shape) < 1
            or noise.shape[0] != len(state) or noise.shape[3] != 4 or not np.isfinite(noise).all()):
        raise ValueError("invalid rollout kernel or [window, draw, step, 4] innovations")
    windows, draws, horizon, _ = noise.shape
    state, anchors = np.repeat(state, draws, axis=0), np.repeat(anchors, draws, axis=0)
    noise = noise.reshape(len(state), horizon, 4)
    weights, scale = np.asarray(model["weights"]), np.asarray(model["noise"])
    core_coef, core_bias = np.asarray(model["core_coef"]), np.asarray(model["core_bias"])
    emission = np.asarray(model["emission"])
    family = np.zeros(len(state), dtype=int)
    result = np.empty((len(state), horizon, 1 + bool(kind)))
    for lead in range(horizon):
        design = _features(kind, state, anchors)
        current = state[:, -1]
        residual = noise[:, lead, :weights.shape[1]] @ scale.T
        delta = design @ weights + residual
        if kernel == "core":
            u = np.minimum(ndtr(noise[:, lead, [0, 2, 3]]), np.nextafter(1., 0.))
            probabilities = softmax(_core_features(design, current) @ core_coef.T + core_bias, axis=1)
            cdf = np.cumsum(probabilities, axis=1)
            cdf[:, -1] = 1.
            chosen = (u[:, :1] >= cdf).sum(axis=1)
            theta = angular.emit_angles(emission, family, current, chosen, u[:, 1], u[:, 2])
        else:
            theta = wrap(current + delta[:, 0])
        if kind is not None:
            peer = chart(kind, state[:, 0]) + delta[:, 1]
            if kind != "torsion":
                ref = chart(kind, anchors[:, 1])
                peer = np.clip(peer, ref - 8., ref + 8.)
            state[:, 0] = inverse(kind, peer)
            result[:, lead, 1] = state[:, 0]
        start = int(kind is not None)
        state[:, start:-1] = state[:, start+1:]
        state[:, -1] = theta
        result[:, lead, 0] = theta
    return result.reshape(windows, draws, horizon, -1)
