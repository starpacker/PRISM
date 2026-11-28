"""Use an observed or recursively updated increment power in target rollouts."""

from dataclasses import dataclass, replace
from numbers import Integral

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
    """Keep a target increment power alongside the base's current and slow states."""

    base: StreamingMemory
    coefficients: tuple[float, float]
    reference_power: float
    rolling: bool

    def __post_init__(self):
        transition = self.base.transition
        dimension = transition.mean.size
        if dimension == 1:
            validate_scalar_base(self.base)
        else:
            if (dimension < 2 or transition.history != 2 or not 0 < self.base.decay < 1
                    or transition.mean.shape != (dimension,) or transition.scale.shape != (dimension,)
                    or transition.coef.shape != (2 * dimension + 1, dimension)
                    or transition.noise.shape != (dimension, dimension) or np.any(transition.scale <= 0)
                    or not all(np.isfinite(a).all() for a in (transition.mean, transition.scale,
                                                              transition.coef, transition.noise))):
                raise ValueError("volatility memory requires a finite coupled streaming transition")
            identity = np.eye(dimension)
            decay = self.base.decay
            drift = np.vstack((np.hstack((decay * identity, (1 - decay) * identity)), transition.coef[:-1].T))
            if max(abs(np.linalg.eigvals(drift))) >= 1:
                raise ValueError("volatility memory requires stable coupled drift")
        if (np.shape(self.coefficients) != (2,) or not np.isfinite(self.coefficients).all()
                or not np.isfinite(self.reference_power) or self.reference_power <= 0):
            raise ValueError("volatility memory needs a positive reference and two finite noise coefficients")

    @property
    def cached_scalars(self):
        return self.base.cached_scalars + 1

    def transfer_to(self, base):
        if base.observed_frames != self.base.observed_frames or base.decay != self.base.decay:
            raise ValueError("volatility transfer needs matching initialization and decay")
        ratio = self.base.transition.scale[0] / base.transition.scale[0]
        return replace(self, base=base, reference_power=self.reference_power * ratio**2)

    def _noise_multiplier(self, power):
        activity = (power - self.reference_power) / (power + self.reference_power)
        shift, slope = self.coefficients
        return np.exp(LOG_SCALE_LIMIT * np.tanh(shift + slope * activity))

    def generate_batch(self, observed, innovations):
        transition = self.base.transition
        dimension = transition.mean.size
        observed, innovations = _batch_inputs(observed, innovations, self.base.observed_frames, dimension)
        if dimension != 1:
            return self._generate_coupled(observed, innovations)
        mean, scale = transition.mean[0], transition.scale[0]
        normalized = (observed - mean) / scale
        memory, current = _encode(normalized, (self.base.decay,))[:, :, 0].T[:, :, None]
        power = _power(normalized)[:, None]
        coefficient, position, intercept = transition.coef[:, 0]
        decay = self.base.decay
        paths = np.empty_like(innovations)
        for lead in range(innovations.shape[2]):
            deviation = transition.noise[0, 0] * self._noise_multiplier(power)
            following = coefficient * memory + position * current + intercept + deviation * innovations[:, :, lead, 0]
            if self.rolling:
                power = decay * power + (1 - decay) * (following - current)**2
            memory, current = decay * memory + (1 - decay) * current, following
            paths[:, :, lead, 0] = mean + scale * following
        return paths

    def _generate_coupled(self, observed, innovations):
        transition = self.base.transition
        dimension = transition.mean.size
        decay = self.base.decay
        normalized = (observed - transition.mean) / transition.scale
        memory, current = np.moveaxis(_encode(normalized, (decay,))[:, :, None], 1, 0)
        power = _power(normalized)[:, None]
        slow, recent, intercept = transition.coef[:dimension], transition.coef[dimension:-1], transition.coef[-1]
        paths = np.empty_like(innovations)
        for lead in range(innovations.shape[2]):
            innovation = innovations[:, :, lead] @ transition.noise.T
            innovation[..., 0] *= self._noise_multiplier(power)
            following = memory @ slow + current @ recent + intercept + innovation
            if self.rolling:
                power = decay * power + (1 - decay) * (following[..., 0] - current[..., 0])**2
            memory, current = decay * memory + (1 - decay) * current, following
            paths[:, :, lead] = transition.mean + transition.scale * following
        return paths


def constant_scaled(base, coefficient):
    transition = base.transition
    noise = transition.noise * np.exp(LOG_SCALE_LIMIT * np.tanh(coefficient))
    return replace(base, transition=replace(transition, noise=noise))


def _passage_loss(confirmations, directions, log_threshold, event_leads, temperature, dwell, n, horizon):
    leads = _checked_leads(event_leads, horizon)
    confirmations, directions = (np.asarray(a) for a in (confirmations, directions))
    threshold = np.broadcast_to(np.asarray(log_threshold, dtype=float), (n,))
    if (not isinstance(dwell, Integral) or not 1 <= dwell <= leads[0]
            or not np.isfinite(temperature) or temperature <= 0 or not np.isfinite(threshold).all()
            or directions.shape != (n,) or not np.isin(directions, (-1, 1)).all()
            or confirmations.shape != (n,) or confirmations.dtype.kind not in "iu"
            or not np.all((dwell <= confirmations) & (confirmations <= horizon + 1))):
        raise ValueError("invalid volatility training passage specification")
    truth = confirmations[:, None] <= np.asarray(leads)
    counts = {direction: (directions == direction).sum() for direction in np.unique(directions)}
    weights = 1. / (len(counts) * np.array([counts[d] for d in directions]))
    lead_weights = np.full(len(leads), .5 / max(1, len(leads) - 1))
    lead_weights[-1] = 1. - lead_weights[:-1].sum()
    indices = np.asarray(leads) - dwell
    onsets = leads[-1] - dwell + 1

    def loss(paths):
        signed = (paths[..., :leads[-1]] - threshold[:, None, None]) * directions[:, None, None]
        margin = signed[..., :onsets]
        for offset in range(1, dwell):
            margin = np.minimum(margin, signed[..., offset:offset + onsets])
        best = np.maximum.accumulate(margin, axis=-1)
        smoothed = expit(best[..., indices] / temperature)
        left = smoothed[:, ::2].mean(axis=1) - truth
        right = smoothed[:, 1::2].mean(axis=1) - truth
        return float(weights @ ((left * right) @ lead_weights))

    return loss


def fit_volatility_noise(base, observed, future, confirmations=None, directions=None, *, log_threshold=None,
                         path_leads, event_leads=(), temperature=.01, dwell=2, pairs, seed, maxiter):
    """Compare a refitted constant, a frozen prefix power and generated-path power."""
    validate_scalar_base(base)
    observed, future = (np.asarray(a, dtype=float) for a in (observed, future))
    if (future.ndim != 3 or future.shape[2] != 1 or observed.shape != (len(future), base.observed_frames, 1)
            or len(future) < 1 or not np.isfinite(future).all() or not np.isfinite(observed).all()
            or not isinstance(pairs, Integral) or pairs < 1 or not isinstance(maxiter, Integral) or maxiter < 1):
        raise ValueError("volatility training requires complete scalar path windows and positive fit budgets")
    n, horizon, _ = future.shape
    path_leads = _checked_leads(path_leads, horizon)
    if len(event_leads):
        passage = _passage_loss(confirmations, directions, log_threshold, event_leads, temperature, dwell, n, horizon)
    else:
        if any(a is not None for a in (confirmations, directions, log_threshold)):
            raise ValueError("event labels require event leads")
        passage = None
    loc, scale = base.transition.mean[0], base.transition.scale[0]
    powers = _power((observed - loc) / scale)
    reference = np.median(powers)
    reference_source = "all_training_prefixes"
    if reference == 0:
        positive = powers[powers > 0]
        if len(positive):
            reference, reference_source = np.median(positive), "positive_training_prefixes"
        else:
            reference, reference_source = base.transition.noise[0, 0]**2, "base_innovation"
    reference = float(max(reference, 1e-12))
    noise = np.random.default_rng(seed).normal(size=(n, 2 * pairs, horizon, 1))
    path_indices = np.asarray(path_leads) - 1
    targets = future[:, None, path_indices, 0]

    def losses(model):
        paths = model.generate_batch(observed, noise)[..., 0]
        selected = paths[..., path_indices]
        distance = np.abs(selected - targets).mean() - .5 * np.abs(selected[:, ::2] - selected[:, 1::2]).mean()
        return float(distance), None if passage is None else passage(paths)

    initial_distance, initial_event = losses(base)
    multiplier = initial_distance / max(initial_event, 1e-12) if passage is not None else 0.

    def optimize(make, start):
        def objective(coefficients):
            distance, event = losses(make(coefficients))
            return distance if event is None else distance + multiplier * event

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
        reference_power=reference, reference_source=reference_source, initial_log_crps=initial_distance, initial_soft_brier=initial_event,
        event_multiplier=multiplier, refit_constant=baseline, prefix_volatility=static, rolling_volatility=recursive)
