"""Bounded state-dependent Gaussian innovations for scalar streaming dynamics."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from prism.v2.rollout_training import paired_rollout_crps, training_arrays, validate_scalar_base
from prism.v2.streaming_memory import StreamingMemory, _generate_batch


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
        validate_scalar_base(self.base)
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

    def step(memory, current, d_memory, d_current, innovations):
        factor, position, deviation, response = _relative_scale(parameters, memory, current)
        innovation = transition.noise[0, 0] * innovations * factor
        following = a * memory + b * current + intercept + innovation

        # Differentiate the scale at the generated state, including its dependence on earlier draws.
        design = np.stack((np.ones_like(position), position, deviation), axis=-1)
        d_logits = (design + (parameters[1] * (1 - position**2))[..., None] * d_current
                    + (parameters[2] * (1 - deviation**2))[..., None] * (d_current - d_memory))
        d_following = (a * d_memory + b * d_current
                       + (innovation * LOG_SCALE_LIMIT * (1 - response**2))[..., None] * d_logits)
        return following, d_following

    return paired_rollout_crps(base, initial, targets, noise, leads, 3, step)


def fit_state_noise(base, observed, future, *, leads, pairs, seed, maxiter):
    """Compare a re-fitted constant scale and a state-dependent scale on common draws.

    Drift, standardization and memory are frozen at the supplied fit. Callers
    supply only training windows. The optimizer changes the scale coefficients
    using free rollout marginal CRPS in the units of the supplied coordinate.
    """
    baseline = StateNoiseMemory(base, np.zeros(3))
    initial, targets, noise, leads = training_arrays(base, observed, future, leads, pairs, seed, maxiter)
    scale = base.transition.scale[0]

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
        training=dict(n_windows=len(initial), seed=int(seed), pairs=int(pairs), leads=leads))
