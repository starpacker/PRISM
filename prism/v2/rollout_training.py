"""Paired-draw CRPS for fitting scalar free rollouts with exponential memory."""

from numbers import Integral

import numpy as np

from prism.v2.multistep_memory import _checked_leads, _spectral_radius
from prism.v2.streaming_memory import _encode


def validate_scalar_base(base):
    transition = base.transition
    if (transition.history != 2 or transition.mean.shape != (1,) or transition.scale.shape != (1,)
            or transition.coef.shape != (3, 1) or transition.noise.shape != (1, 1)):
        raise ValueError("rollout refinement requires a scalar streaming transition")
    if (not all(np.isfinite(x).all() for x in (transition.mean, transition.scale, transition.coef, transition.noise))
            or transition.scale[0] <= 0 or transition.noise[0, 0] == 0 or not 0 < base.decay < 1):
        raise ValueError("rollout refinement requires finite scales, drift and memory decay")
    if _spectral_radius(base.decay, transition.coef[:, 0]) >= 1:
        raise ValueError("rollout refinement requires a stable base drift")


def training_arrays(base, observed, future, leads, pairs, seed, maxiter):
    observed, future = (np.asarray(values, dtype=float) for values in (observed, future))
    if observed.ndim != 3 or observed.shape[1:] != (base.observed_frames, 1) or not len(observed):
        raise ValueError("expected complete scalar training histories")
    if future.ndim != 3 or future.shape[0] != len(observed) or future.shape[2] != 1:
        raise ValueError("expected scalar training futures paired with their histories")
    if not np.isfinite(observed).all() or not np.isfinite(future).all():
        raise ValueError("training windows must be finite")
    if any(not isinstance(n, Integral) or isinstance(n, bool) or n < 1 for n in (pairs, maxiter)):
        raise ValueError("pairs and maxiter must be positive integers")
    leads = _checked_leads(leads, future.shape[1])
    mean, scale = base.transition.mean[0], base.transition.scale[0]
    initial = (_encode(observed, (base.decay,))[:, :, 0] - mean) / scale
    targets = (future[:, np.asarray(leads) - 1, 0] - mean) / scale
    noise = np.random.default_rng(seed).normal(size=(leads[-1], len(observed), 2 * pairs))
    return initial, targets, noise, leads


def paired_rollout_crps(base, initial, targets, noise, leads, parameter_count, step):
    """Propagate generated states and their sensitivities, with independent draw pairs."""
    memory, current = initial.T[:, :, None]
    d_memory = np.zeros((*noise.shape[1:], parameter_count))
    d_current = np.zeros_like(d_memory)
    lead_index = {lead: index for index, lead in enumerate(leads)}
    score, derivative = 0., np.zeros(parameter_count)
    for lead, innovations in enumerate(noise, 1):
        following, d_following = step(memory, current, d_memory, d_current, innovations)
        if lead in lead_index:
            residual = following - targets[:, lead_index[lead], None]
            pair_delta = following[:, ::2] - following[:, 1::2]
            pair_derivative = d_following[:, ::2] - d_following[:, 1::2]
            score += np.abs(residual).mean() - .5 * np.abs(pair_delta).mean()
            derivative += ((np.sign(residual)[..., None] * d_following).mean(axis=(0, 1))
                           - .5 * (np.sign(pair_delta)[..., None] * pair_derivative).mean(axis=(0, 1)))
        memory = base.decay * memory + (1 - base.decay) * current
        d_memory = base.decay * d_memory + (1 - base.decay) * d_current
        current, d_current = following, d_following
    return float(score / len(leads)), derivative / len(leads)
