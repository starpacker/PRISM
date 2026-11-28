"""Circular phase transitions with simultaneous physical messages in both directions."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from prism.v2.relational_dynamics import chart, inverse, wrap
from prism.v3 import angular_phase as phase

AUXILIARY = ("torsion", "distance", "angle", "soft_contact")


def _peer(kind, value, reference):
    relative = chart(kind, value) - chart(kind, reference)
    if kind == "torsion":
        transformed = (np.sin(relative), np.cos(relative) - 1.)
    else:
        position = np.tanh(relative)
        transformed = (position, position ** 2)
    return np.column_stack(transformed)


def target_design(history, mode, kind=None, value=None, reference=None, *, messages=True):
    """Residual logit features of H3/H4 and the current typed peer coordinate."""
    history = np.asarray(history)
    width = history.shape[1]
    if width not in (3, 4) or (kind is not None and width != 3):
        raise ValueError("target supports H3, H4, or H3 with one current auxiliary")
    state = phase.physical_states(history[:, -1])
    core = state[:, None] == np.arange(4)
    active = np.asarray(mode)
    base = np.column_stack((np.ones(len(history)), core, active, core * active[:, None]))
    if width == 4:
        delta = wrap(history[:, 0] - history[:, 1])
        same = phase.physical_states(history[:, 0]) == phase.physical_states(history[:, 1])
        extra = np.column_stack((np.sin(delta), np.cos(delta) - 1., same))
        return np.column_stack((base, extra, (core[:, :, None] * extra[:, None]).reshape(len(history), -1)))
    if kind is None:
        return base
    known = np.broadcast_to(np.asarray(kind), (len(history),))
    peer = np.zeros((len(history), len(AUXILIARY), 2))
    if messages:
        for i, modality in enumerate(AUXILIARY):
            take = known == modality
            if take.any():
                peer[take, i] = _peer(modality, np.broadcast_to(value, known.shape)[take],
                                      np.broadcast_to(reference, known.shape)[take])
    flat = peer.reshape(len(history), -1)
    return np.column_stack((base, flat, (core[:, :, None] * flat[:, None]).reshape(len(history), -1)))


def _adjusted_logits(weights, probability, x):
    return np.log(np.maximum(probability, 1e-10)) + x @ weights


def target_probabilities(weights, probability, x):
    return softmax(_adjusted_logits(np.asarray(weights), probability, x), axis=1)


def fit_target(features, baseline, outcomes):
    """Fit regularized multinomial residuals against frozen R1 phase logits."""
    x = np.asarray(features)
    y = np.asarray(outcomes, dtype=int)
    rows, count = x.shape
    baseline_log = np.log(np.maximum(baseline, 1e-10))
    penalty = .002

    def objective(flat):
        coef = flat.reshape(count, 4)
        logits = baseline_log + x @ coef
        log_z = logsumexp(logits, axis=1)
        loss = np.mean(log_z - logits[np.arange(rows), y]) + .5 * penalty * np.sum(coef ** 2)
        grad = np.exp(logits - log_z[:, None])
        grad[np.arange(rows), y] -= 1.
        return loss, (x.T @ grad / rows + penalty * coef).ravel()

    fit = minimize(objective, np.zeros(count * 4), jac=True, method="L-BFGS-B",
                   options={"maxiter": 80, "ftol": 1e-10})
    if not fit.success:
        raise RuntimeError(f"phase residual fit failed: {fit.message}")
    return fit.x.reshape(count, 4)


def auxiliary_design(kind, current, reference, target):
    """H1 self state and messages derived from the current target H3."""
    z, anchor = chart(kind, current), chart(kind, reference)
    relative = z - anchor
    if kind == "torsion":
        own = np.column_stack((np.ones_like(z), np.sin(relative), np.cos(relative) - 1.,
                               np.sin(3 * z), np.cos(3 * z)))
    else:
        bounded = np.clip(relative, -8., 8.)
        own = np.column_stack((np.ones_like(z), bounded, np.tanh(bounded), np.tanh(bounded) ** 2))
    theta = np.asarray(target)
    change = wrap(np.diff(theta[:, -3:], axis=1))
    message = np.column_stack((np.sin(theta[:, -1]), np.cos(theta[:, -1]),
                               np.sin(change), np.abs(change),
                               phase.physical_states(theta[:, -1])[:, None] == np.arange(4)))
    return own, message


def fit_auxiliary(kind, current, following, reference, target):
    own, message = auxiliary_design(kind, current, reference, target)
    message_mean = message.mean(axis=0)
    x = np.column_stack((own, message - message_mean))
    difference = chart(kind, following) - chart(kind, current)
    if kind == "torsion":
        difference = wrap(difference)
    covariance = x.T @ x / len(x)
    weights = np.linalg.solve(covariance + .005 * np.eye(x.shape[-1]), x.T @ difference / len(x))
    sigma = np.sqrt(np.mean((difference - x @ weights) ** 2))
    return dict(own=weights[:own.shape[-1]].tolist(), message=weights[own.shape[-1]:].tolist(),
                mean=message_mean.tolist(), sigma=float(max(sigma, 1e-8)))


def auxiliary_step(kind, weights, current, reference, target, noise, *, messages=True):
    own, message = auxiliary_design(kind, current, reference, target)
    increment = own @ np.asarray(weights["own"])
    feedback = (message - weights["mean"]) @ np.asarray(weights["message"])
    if messages:
        increment = increment + feedback
    following = chart(kind, current) + increment + np.asarray(noise) * weights["sigma"]
    if kind != "torsion":
        anchor = chart(kind, reference)
        following = anchor + np.clip(following - anchor, -8., 8.)
    return inverse(kind, following), feedback


def generate(base, fitted, target, static, family, uniforms, phase_uniforms, *, auxiliary_kind=None,
             auxiliary=None, auxiliary_reference=None, noise=None, messages=True):
    """Advance H3/H4 target and optional H1 auxiliary from the same pre-step state.

    Inputs contain only fixed static descriptors, retained coordinates and innovations.
    Returns physical paths and feedback magnitudes, with no task readout.
    """
    target = np.asarray(target, dtype=float)
    static = np.asarray(static, dtype=float)
    family = np.asarray(family)
    windows, samples, steps, features = uniforms.shape
    if len(target) != windows or features != 3 or np.shape(phase_uniforms) != (windows, samples):
        raise ValueError("wrong physical paths or innovation shape")
    if auxiliary_kind is not None and (np.shape(auxiliary) != (windows,) or
                                       np.shape(auxiliary_reference) != (windows,) or
                                       np.shape(noise) != (windows, samples, steps)):
        raise ValueError("one current auxiliary and independent innovation are required")
    family_full = np.repeat(family, samples)
    static_full = np.repeat(static, samples, axis=0)
    initial = phase.phase_features(target[:, -3:], static, family)
    high_probability = base["mixture"].predict_proba(initial)[:, 1]
    latent = (phase_uniforms < high_probability[:, None]).ravel()
    lag = np.repeat(target, samples, axis=0)
    uniforms = uniforms.reshape(windows * samples, steps, 3)
    if auxiliary_kind is not None:
        peer = np.repeat(auxiliary, samples)
        reference = np.repeat(auxiliary_reference, samples)
        normal = noise.reshape(windows * samples, steps)
        key = "coupled"
    else:
        peer = reference = None
        key = f"h{target.shape[1]}"
    out = np.empty((len(lag), steps, 1 + int(peer is not None)))
    feedback = np.zeros((len(lag), 2))
    for lead in range(steps):
        phase_inputs = phase.phase_features(lag[:, -3:], static_full, family_full, latent)
        prior = base["phase_mixture"].predict_proba(phase_inputs)
        target_inputs = target_design(lag, latent, auxiliary_kind, peer, reference, messages=messages)
        probability = target_probabilities(fitted["target"][key], prior, target_inputs)
        cdf = np.minimum(np.cumsum(probability, axis=1), 1.)
        cdf[:, -1] = 1.
        core = (uniforms[:, lead, 0, None] >= cdf).sum(axis=1)
        angle = phase.emit_angles(base["emission"], family_full, lag[:, -1], core,
                                  uniforms[:, lead, 1], uniforms[:, lead, 2])
        if auxiliary_kind is not None:
            new_peer, influence = auxiliary_step(auxiliary_kind, fitted["auxiliary"][auxiliary_kind], peer,
                                                   reference, lag, normal[:, lead], messages=messages)
            if messages:
                no_message_inputs = target_design(lag, latent, auxiliary_kind, peer, reference, messages=False)
                disconnected = target_probabilities(fitted["target"][key], prior, no_message_inputs)
                feedback[:, 0] += .5 * np.abs(probability - disconnected).sum(axis=1)
                feedback[:, 1] += np.abs(influence)
            peer = new_peer
            out[:, lead, 1] = new_peer
        lag[:, :-1] = lag[:, 1:]
        lag[:, -1] = angle
        out[:, lead, 0] = angle
    return out.reshape(windows, samples, steps, out.shape[-1]), feedback.reshape(windows, samples, 2).mean(1) / steps
