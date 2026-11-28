"""Matched affine and bounded nonlinear drift corrections for scalar rollouts."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from prism.v2.multistep_memory import _spectral_radius, _stable_recurrence
from prism.v2.rollout_training import paired_rollout_crps, training_arrays, validate_scalar_base
from prism.v2.streaming_memory import StreamingMemory, _generate_batch


COEFFICIENT_LIMITS = (0.06, 0.18, 0.18)
# Maps (bias, position, position-minus-memory) to (memory, position, bias).
_AFFINE_CORRECTION = np.array([[0., 0., -1.], [0., 1., 1.], [1., 0., 0.]])


def _features(memory, current, nonlinear):
    gap = current - memory
    if nonlinear:
        return np.tanh(current), np.tanh(gap)
    return current, gap


@dataclass(frozen=True)
class ResidualDriftMemory:
    """A fixed streaming state with three fitted drift corrections and fixed noise."""

    base: StreamingMemory
    coefficients: np.ndarray
    nonlinear: bool

    def __post_init__(self):
        validate_scalar_base(self.base)
        coefficients = np.array(self.coefficients, dtype=float, copy=True)
        if coefficients.shape != (3,) or not np.isfinite(coefficients).all():
            raise ValueError("expected three finite drift coefficients")
        coefficients.setflags(write=False)
        object.__setattr__(self, "coefficients", coefficients)
        if self.linear_part_spectral_radius >= 1:
            raise ValueError("the affine drift must be stable")

    @property
    def mean(self):
        return self.base.transition.mean

    @property
    def cached_scalars(self):
        return self.base.cached_scalars

    @property
    def linear_coefficients(self):
        # For a bounded residual the frozen linear part controls the tails.
        affine = self.base.transition.coef[:, 0]
        return affine if self.nonlinear else affine + _AFFINE_CORRECTION @ self.coefficients

    @property
    def linear_part_spectral_radius(self):
        return _spectral_radius(self.base.decay, self.linear_coefficients)

    def step_with_innovation(self, histories, innovations):
        transition = self.base.transition
        z = (histories[:, :, 0] - transition.mean[0]) / transition.scale[0]
        position, gap = _features(z[:, 0], z[:, 1], self.nonlinear)
        bias, a, b = self.coefficients
        correction = bias + a * position + b * gap
        return transition.step_with_innovation(histories, innovations) + transition.scale[0] * correction[:, None]

    def generate_batch(self, observed, innovations):
        # The affine control can deploy the existing fused linear kernel.
        kernel = self if self.nonlinear else replace(self.base.transition, coef=self.linear_coefficients[:, None])
        return _generate_batch(kernel, observed, innovations, self.base.observed_frames, (self.base.decay,))


def _score_and_gradient(parameters, base, initial, targets, noise, leads, *, nonlinear):
    transition = base.transition
    a, b, intercept = transition.coef[:, 0]
    bias, position_weight, gap_weight = parameters
    sigma = transition.noise[0, 0]

    def step(memory, current, d_memory, d_current, innovations):
        position, gap = _features(memory, current, nonlinear)
        following = a * memory + b * current + intercept + sigma * innovations
        following += bias + position_weight * position + gap_weight * gap
        d_position, d_gap = d_current, d_current - d_memory
        if nonlinear:
            d_position = (1 - position**2)[..., None] * d_position
            d_gap = (1 - gap**2)[..., None] * d_gap
        derivative = (a * d_memory + b * d_current + position_weight * d_position + gap_weight * d_gap
                      + np.stack((np.ones_like(position), position, gap), axis=-1))
        return following, derivative

    return paired_rollout_crps(base, initial, targets, noise, leads, 3, step)


def _linear_constraint(base):
    stability = _stable_recurrence(base.decay)
    matrix = stability.A[:, :3]
    offset = matrix @ base.transition.coef[:, 0]
    return LinearConstraint(matrix @ _AFFINE_CORRECTION, stability.lb - offset, stability.ub - offset)


def fit_residual_drifts(base, observed, future, *, leads, pairs, seed, maxiter):
    """Refine two drifts on identical training windows and innovation draws."""
    validate_scalar_base(base)
    initial, targets, noise, leads = training_arrays(base, observed, future, leads, pairs, seed, maxiter)
    scale = base.transition.scale[0]
    start = np.zeros(3)
    initial_score = _score_and_gradient(start, base, initial, targets, noise, leads, nonlinear=False)[0] * scale
    if not np.isfinite(initial_score):
        raise ValueError("initial drift CRPS is nonfinite")

    models, diagnostics = {}, {}
    for name in ("linear", "nonlinear"):
        nonlinear = name == "nonlinear"

        def objective(parameters):
            score, gradient = _score_and_gradient(parameters, base, initial, targets, noise, leads,
                                                  nonlinear=nonlinear)
            return score * scale, gradient * scale

        constraints = () if nonlinear else (_linear_constraint(base),)
        result = minimize(objective, start, jac=True, method="SLSQP", constraints=constraints,
                          bounds=[(-limit, limit) for limit in COEFFICIENT_LIMITS],
                          options={"maxiter": int(maxiter), "ftol": 1e-10})
        accepted = bool(np.isfinite(result.x).all() and np.isfinite(result.fun) and result.fun < initial_score - 1e-12)
        if accepted and not nonlinear:
            affine = base.transition.coef[:, 0] + _AFFINE_CORRECTION @ result.x
            accepted = _spectral_radius(base.decay, affine) < 1.
        model = ResidualDriftMemory(base, result.x if accepted else start, nonlinear=nonlinear)
        models[name] = model
        diagnostics[name] = dict(crps=float(result.fun) if accepted else float(initial_score),
            linear_part_spectral_radius=model.linear_part_spectral_radius, accepted=accepted,
            success=bool(result.success), iterations=int(result.nit), evaluations=int(result.nfev),
            status=int(result.status), message=str(result.message))
    return models, dict(initial_crps=float(initial_score), **diagnostics,
                        training=dict(n_windows=len(initial), leads=leads, pairs=int(pairs), seed=int(seed)))
