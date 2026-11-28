"""Finite causal memory of a physical scalar series."""

import numpy as np


def update_moments(state, value, dt_ns, half_lives_ns):
    """Advance fast mean, slow mean and variance about the slow mean."""
    state, value = np.asarray(state, dtype=float), np.asarray(value, dtype=float)
    scales = np.asarray(half_lives_ns, dtype=float)
    if (state.shape != (*value.shape, 3) or scales.shape != (2,) or (scales <= 0).any()
            or dt_ns <= 0 or not np.isfinite(scales).all() or not np.isfinite(dt_ns)):
        raise ValueError("invalid state or physical-time parameters for moment memory")
    fast, slow, variance = np.moveaxis(state, -1, 0)
    a, b = -np.expm1(-np.log(2.) * dt_ns/scales)
    change = value - slow
    return np.stack((fast + a*(value-fast), slow + b*change, (1-b)*(variance + b*change**2)), axis=-1)


def init_moments(observations, dt_ns, half_lives_ns):
    """Initialize from oldest to latest using only the permitted initial observations."""
    values = np.asarray(observations, dtype=float)
    if values.ndim < 1 or values.shape[-1] == 0 or not np.isfinite(values).all():
        raise ValueError("moment initialization needs finite observations")
    first = values[..., 0]
    state = np.stack((first, first, np.zeros_like(first)), axis=-1)
    for value in np.moveaxis(values[..., 1:], -1, 0):
        state = update_moments(state, value, dt_ns, half_lives_ns)
    return state
