"""Bounded state-dependent Gaussian innovations for scalar streaming dynamics."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.optimize import minimize

from prism.v2.multistep_memory import _checked_leads
from prism.v2.streaming_memory import StreamingMemory, _encode, _generate_batch


LOG_SCALE_LIMIT = np.log(4.)


def _relative_scale(parameters, memory, current):
    position = np.tanh(current)
    deviation = np.tanh(current - memory)
    response = np.tanh(parameters[0] + parameters[1] * position + parameters[2] * deviation)
    return np.exp(LOG_SCALE_LIMIT * response), position, deviation, response


@dataclass(frozen=True)
class StateNoiseMemory:
    """Keep the same stable drift and two-scalar state while fitting innovation scale."""

    base: StreamingMemory
    coefficients: np.ndarray

    def __post_init__(self):
        transition = self.base.transition
        if (transition.mean.shape != (1,) or transition.scale.shape != (1,) or transition.history != 2
                or transition.coef.shape != (3, 1) or transition.noise.shape != (1, 1)):
            raise ValueError("state noise requires a scalar streaming transition")
        if (not all(np.isfinite(array).all() for array in (transition.mean, transition.scale,
                                                           transition.coef, transition.noise))
                or transition.scale[0] <= 0 or transition.noise[0, 0] == 0 or not 0 < self.base.decay < 1):
            raise ValueError("state noise requires finite scales, drift and memory decay")
        drift = [[self.base.decay, 1 - self.base.decay], transition.coef[:2, 0]]
        if np.max(np.abs(np.linalg.eigvals(drift))) >= 1:
            raise ValueError("state noise requires a stable base drift")
        coefficients = np.array(self.coefficients, dtype=float, copy=True)
        if coefficients.shape != (3,) or not np.isfinite(coefficients).all():
            raise ValueError("expected three finite noise coefficients")
        coefficients.setflags(write=False)
        object.__setattr__(self, "coefficients", coefficients)

    @property
    def mean(self):
        return self.base.transition.mean

    @property
    def cached_scalars(self):
        return self.base.cached_scalars

    def step_with_innovation(self, histories, innovations):
        transition = self.base.transition
        normalized = (histories[:, :, 0] - transition.mean[0]) / transition.scale[0]
        multiplier, *_ = _relative_scale(self.coefficients, normalized[:, 0], normalized[:, 1])
        return transition.step_with_innovation(histories, innovations * multiplier[:, None])

    def generate_batch(self, observed, innovations):
        """Generate from the permitted prefix and externally supplied normal draws."""
        return _generate_batch(self, observed, innovations, self.base.observed_frames, (self.base.decay,))


def _crps_and_gradient(parameters, base, initial, targets, noise, leads):
    """CRPS from independent path pairs and its derivative through the recurrence."""
    transition = base.transition
    a, b, intercept = transition.coef[:, 0]
    memory, current = initial.T[:, :, None]
    d_memory = np.zeros((*noise.shape[1:], 3))
    d_current = np.zeros_like(d_memory)
    lead_index = {lead: index for index, lead in enumerate(leads)}
    score, derivative = 0., np.zeros(3)
    for step, innovations in enumerate(noise, 1):
        factor, position, deviation, response = _relative_scale(parameters, memory, current)
        innovation = transition.noise[0, 0] * innovations * factor
        following = a * memory + b * current + intercept + innovation

        # Differentiate the scale at the generated state, including its dependence on earlier draws.
        design = np.stack((np.ones_like(position), position, deviation), axis=-1)
        d_logits = (design + (parameters[1] * (1 - position**2))[..., None] * d_current
                    + (parameters[2] * (1 - deviation**2))[..., None] * (d_current - d_memory))
        d_following = (a * d_memory + b * d_current
                       + (innovation * LOG_SCALE_LIMIT * (1 - response**2))[..., None] * d_logits)
        if step in lead_index:
            residual = following - targets[:, lead_index[step], None]
            pair_delta = following[:, ::2] - following[:, 1::2]
            pair_derivative = d_following[:, ::2] - d_following[:, 1::2]
            score += np.abs(residual).mean() - .5 * np.abs(pair_delta).mean()
            derivative += ((np.sign(residual)[..., None] * d_following).mean(axis=(0, 1))
                           - .5 * (np.sign(pair_delta)[..., None] * pair_derivative).mean(axis=(0, 1)))
        memory = base.decay * memory + (1 - base.decay) * current
        d_memory = base.decay * d_memory + (1 - base.decay) * d_current
        current, d_current = following, d_following
    return float(score / len(leads)), derivative / len(leads)


def fit_state_noise(base, observed, future, *, leads, pairs, seed, maxiter):
    """Compare a re-fitted constant scale and a state-dependent scale on common draws.

    Drift, standardization and memory are frozen at the supplied fit. Callers
    supply only training windows. The optimizer changes the scale coefficients
    using free rollout marginal CRPS in the units of the supplied coordinate.
    """
    baseline = StateNoiseMemory(base, np.zeros(3))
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
    mean, scale = baseline.mean[0], base.transition.scale[0]
    initial = (_encode(observed, (base.decay,))[:, :, 0] - mean) / scale
    targets = (future[:, np.asarray(leads) - 1, 0] - mean) / scale
    noise = np.random.default_rng(seed).normal(size=(leads[-1], len(observed), 2 * pairs))

    def objective(parameters):
        score, gradient = _crps_and_gradient(parameters, base, initial, targets, noise, leads)
        return score * scale, gradient * scale

    initial_score, _ = objective(baseline.coefficients)
    if not np.isfinite(initial_score):
        raise ValueError("initial rollout CRPS is nonfinite")

    def update(start, start_score, dimensions):
        def reduced(parameters):
            vector = np.zeros(3)
            vector[:dimensions] = parameters
            score, gradient = objective(vector)
            return score, gradient[:dimensions]

        result = minimize(reduced, start[:dimensions], jac=True, method="L-BFGS-B",
                          bounds=[(-3., 3.)] * dimensions,
                          options={"maxiter": int(maxiter), "ftol": 1e-11, "gtol": 1e-7})
        accepted = bool(np.isfinite(result.x).all() and np.isfinite(result.fun) and result.fun < start_score)
        coefficients = np.zeros(3) if accepted else start
        if accepted:
            coefficients[:dimensions] = result.x
        return StateNoiseMemory(base, coefficients), dict(
            crps=float(result.fun) if accepted else start_score, accepted=accepted,
            success=bool(result.success), iterations=int(result.nit), evaluations=int(result.nfev),
            status=int(result.status), message=str(result.message))

    constant, const_fit = update(baseline.coefficients, initial_score, 1)
    conditional, cond_fit = update(constant.coefficients, const_fit["crps"], 3)
    return {"constant": constant, "conditional": conditional}, dict(
        initial_crps=initial_score, constant=const_fit, conditional=cond_fit,
        training=dict(n_windows=len(observed), seed=int(seed), pairs=int(pairs), leads=leads))
