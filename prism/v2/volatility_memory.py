"""Use an observed or recursively updated increment power in scalar rollouts."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from prism.v2.dynamics import _batch_inputs
from prism.v2.multistep_memory import _checked_leads
from prism.v2.rollout_training import validate_scalar_base
from prism.v2.state_dependent_noise import LOG_SCALE_LIMIT
from prism.v2.streaming_memory import StreamingMemory, _encode


def _power(normalized):
    return (np.diff(normalized[..., 0], axis=1)**2).mean(axis=1)


@dataclass(frozen=True)
class VolatilityMemory:
    """Three persistent scalars for the slow state, current position and increment power."""

    base: StreamingMemory
    coefficients: tuple[float, float]
    reference_power: float
    rolling: bool

    def __post_init__(self):
        validate_scalar_base(self.base)
        if (np.shape(self.coefficients) != (2,) or not np.isfinite(self.coefficients).all()
                or not np.isfinite(self.reference_power) or self.reference_power <= 0):
            raise ValueError("volatility memory needs a positive reference and two finite noise coefficients")

    @property
    def cached_scalars(self):
        return 3

    def generate_batch(self, observed, innovations):
        transition = self.base.transition
        observed, innovations = _batch_inputs(observed, innovations, self.base.observed_frames, 1)
        mean, scale = transition.mean[0], transition.scale[0]
        normalized = (observed - mean) / scale
        memory, current = _encode(normalized, (self.base.decay,))[:, :, 0].T[:, :, None]
        power = _power(normalized)[:, None]
        coefficient, position, intercept = transition.coef[:, 0]
        shift, slope = self.coefficients
        decay = self.base.decay
        paths = np.empty_like(innovations)
        for lead in range(innovations.shape[2]):
            activity = (power - self.reference_power) / (power + self.reference_power)
            deviation = transition.noise[0, 0] * np.exp(LOG_SCALE_LIMIT * np.tanh(shift + slope * activity))
            following = coefficient * memory + position * current + intercept + deviation * innovations[:, :, lead, 0]
            if self.rolling:
                power = decay * power + (1 - decay) * (following - current)**2
            memory, current = decay * memory + (1 - decay) * current, following
            paths[:, :, lead, 0] = mean + scale * following
        return paths


def constant_scaled(base, coefficient):
    transition = base.transition
    noise = transition.noise * np.exp(LOG_SCALE_LIMIT * np.tanh(coefficient))
    return replace(base, transition=replace(transition, noise=noise))


def fit_volatility_noise(base, observed, future, confirmations, directions, *, log_threshold, path_leads,
                         event_leads, temperature, pairs, seed, maxiter):
    """Compare a refitted constant, a frozen prefix power and generated-path power."""
    validate_scalar_base(base)
    observed, future, directions = (np.asarray(a) for a in (observed, future, directions))
    n, horizon = future.shape[:2]
    path_leads, event_leads = _checked_leads(path_leads, horizon), _checked_leads(event_leads, horizon)
    if (event_leads[0] < 2 or len(observed) != n or n < 1 or temperature <= 0 or pairs < 1
            or not np.isin(directions, (-1, 1)).all() or len(directions) != n):
        raise ValueError("invalid volatility training window or passage specification")
    loc, scale = base.transition.mean[0], base.transition.scale[0]
    reference = float(max(np.median(_power((observed - loc) / scale)), 1e-12))
    truth = np.asarray(confirmations)[:, None] <= np.asarray(event_leads)
    counts = {direction: (directions == direction).sum() for direction in np.unique(directions)}
    weights = 1. / (len(counts) * np.array([counts[d] for d in directions]))
    lead_weights = np.full(len(event_leads), .5 / max(1, len(event_leads) - 1))
    lead_weights[-1] = 1. - lead_weights[:-1].sum()
    noise = np.random.default_rng(seed).normal(size=(n, 2 * pairs, horizon, 1))
    path_indices = np.asarray(path_leads) - 1
    event_indices = np.asarray(event_leads) - 2
    targets = future[:, None, path_indices, 0]

    def losses(model):
        paths = model.generate_batch(observed, noise)[..., 0]
        selected = paths[..., path_indices]
        distance = np.abs(selected - targets).mean() - .5 * np.abs(selected[:, ::2] - selected[:, 1::2]).mean()
        signed = (paths - log_threshold) * directions[:, None, None]
        best = np.maximum.accumulate(np.minimum(signed[..., :-1], signed[..., 1:]), axis=-1)
        smoothed = expit(best[..., event_indices] / temperature)
        left = smoothed[:, ::2].mean(axis=1) - truth
        right = smoothed[:, 1::2].mean(axis=1) - truth
        return float(distance), float(weights @ ((left * right) @ lead_weights))

    initial_distance, initial_event = losses(base)
    multiplier = initial_distance / max(initial_event, 1e-12)

    def optimize(make, start):
        def objective(coefficients):
            distance, passage = losses(make(coefficients))
            return distance + multiplier * passage

        initial_score = objective(start)
        result = minimize(objective, start, method="L-BFGS-B", bounds=[(-2., 2.)] * len(start),
                          options={"maxiter": maxiter, "ftol": 1e-9, "gtol": 1e-6})
        accepted = bool(np.isfinite(result.fun) and result.fun < initial_score - 1e-12)
        parameters = result.x if accepted else np.asarray(start)
        fitted = make(parameters)
        distance, event = losses(fitted)
        return fitted, dict(coefficients=parameters.tolist(), final_log_crps=distance, final_soft_brier=event,
                            accepted=accepted, converged=bool(result.success), evaluations=int(result.nfev),
                            iterations=int(result.nit), message=str(result.message))

    constant, baseline = optimize(lambda p: constant_scaled(base, p[0]), [0.])
    warm = (baseline["coefficients"][0], 0.)
    prefix, static = optimize(lambda p: VolatilityMemory(base, tuple(p), reference, False), warm)
    rolling, recursive = optimize(lambda p: VolatilityMemory(base, tuple(p), reference, True), warm)
    return dict(refit_constant=constant, prefix_volatility=prefix, rolling_volatility=rolling), dict(
        reference_power=reference, initial_log_crps=initial_distance, initial_soft_brier=initial_event,
        event_multiplier=multiplier, refit_constant=baseline, prefix_volatility=static, rolling_volatility=recursive)
