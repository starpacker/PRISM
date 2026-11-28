"""Refine a scalar streaming forecast on free-rollout Gaussian marginal CRPS."""

from dataclasses import replace
from numbers import Integral

import numpy as np
from scipy.optimize import LinearConstraint, minimize
from scipy.special import ndtr

from prism.memory import discounted_past
from prism.v2.streaming_memory import StreamingMemory


_RADIUS_LIMIT = 1 - 1e-7


def _state_matrix(decay, parameters):
    return np.array([[decay, 1 - decay], parameters[:2]])


def _spectral_radius(decay, parameters):
    return float(np.max(np.abs(np.linalg.eigvals(_state_matrix(decay, parameters)))))


def _stable_recurrence(decay):
    # Jury inequalities for the roots of the characteristic polynomial,
    # applied after scaling the roots by the desired spectral radius.
    radius = _RADIUS_LIMIT
    update = 1 - decay
    matrix = [[-update, decay - radius, 0, 0],
              [-update, decay + radius, 0, 0],
              [update, -decay, 0, 0]]
    constant = np.array([radius**2 - radius * decay, radius**2 + radius * decay, radius**2])
    return LinearConstraint(matrix, -constant, np.inf)


def _marginal_crps(parameters, *, decay, initial_state, targets, leads):
    matrix = _state_matrix(decay, parameters)
    intercept = np.array([0, parameters[2]])
    innovation = np.diag([0, np.exp(2 * parameters[3])])
    propagation = np.eye(2)
    offset = np.zeros(2)
    covariance = np.zeros((2, 2))
    weights, shifts, deviations = [], [], []
    for lead in range(1, leads[-1] + 1):
        propagation = matrix @ propagation
        offset = matrix @ offset + intercept
        covariance = matrix @ covariance @ matrix.T + innovation
        if lead in leads:
            weights.append(propagation[1].copy())
            shifts.append(offset[1])
            deviations.append(np.sqrt(covariance[1, 1]))
    residuals = initial_state @ np.asarray(weights).T + shifts - targets
    z = residuals / deviations
    scores = residuals * (2 * ndtr(z) - 1) + np.asarray(deviations) * (
        np.sqrt(2 / np.pi) * np.exp(-0.5 * z**2) - 1 / np.sqrt(np.pi)
    )
    return float(scores.mean())


def refine_streaming(
    model: StreamingMemory,
    observed: np.ndarray,
    future: np.ndarray,
    *,
    leads: tuple[int, ...],
    maxiter: int,
) -> tuple[StreamingMemory, dict]:
    """Optimize marginal CRPS at one-indexed leads using only supplied training arrays.

    The mean and covariance propagate from the observed prefix through generated
    states. The fit changes drift and innovation scale, while observation length,
    decay, standardization and the two-scalar recurrent state stay fixed.
    """
    transition = model.transition
    if (transition.history != 2 or transition.mean.shape != (1,) or transition.scale.shape != (1,)
            or transition.coef.shape != (3, 1) or transition.noise.shape != (1, 1)):
        raise ValueError("refinement requires a scalar streaming transition")
    if (not all(np.isfinite(x).all() for x in (transition.mean, transition.scale,
                                               transition.coef, transition.noise))
            or transition.scale[0] <= 0 or transition.noise[0, 0] == 0 or not 0 < model.decay < 1):
        raise ValueError("refinement requires finite parameters and a valid scale and decay")
    if not isinstance(maxiter, Integral) or isinstance(maxiter, bool) or maxiter < 1:
        raise ValueError("maxiter must be a positive integer")
    observed = np.asarray(observed, dtype=float)
    future = np.asarray(future, dtype=float)
    if observed.ndim != 3 or observed.shape[1:] != (model.observed_frames, 1) or not len(observed):
        raise ValueError("observed must contain complete scalar histories")
    if future.ndim != 3 or future.shape[0] != len(observed) or future.shape[2] != 1:
        raise ValueError("future must contain scalar trajectories aligned with observed")
    if not leads or any(not isinstance(x, Integral) or isinstance(x, bool)
                        or not 1 <= x <= future.shape[1] for x in leads) or len(set(leads)) != len(leads):
        raise ValueError("leads must be distinct positive integers within the supplied future")
    if not np.isfinite(observed).all() or not np.isfinite(future).all():
        raise ValueError("observed and future must be finite")
    leads = tuple(sorted(map(int, leads)))

    mean, scale = float(transition.mean[0]), float(transition.scale[0])
    standardized = (observed[:, :, 0] - mean) / scale
    summary = discounted_past(standardized.T, model.decay)[-1]
    initial_state = np.column_stack((summary, standardized[:, -1]))
    targets = (future[:, np.asarray(leads) - 1, 0] - mean) / scale
    initial = np.r_[transition.coef[:, 0], np.log(abs(transition.noise[0, 0]))]

    def objective(parameters):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return _marginal_crps(parameters, decay=model.decay, initial_state=initial_state,
                                  targets=targets, leads=leads)

    initial_score = objective(initial)
    if not np.isfinite(initial_score * scale):
        raise ValueError("initial multi-step objective is nonfinite")
    initial_radius = _spectral_radius(model.decay, initial)
    start = initial.copy()
    if initial_radius > _RADIUS_LIMIT:
        start[:2] = 0
        if model.decay > _RADIUS_LIMIT:
            # Trace and determinant both vanish for this feasible start.
            start[:2] = (-model.decay**2 / (1 - model.decay), -model.decay)
    max_intercept = max(10, abs(initial[2]) + 3)
    bounds = [(None, None), (None, None), (-max_intercept, max_intercept),
              (initial[3] - 8, initial[3] + 8)]
    result = minimize(objective, start, method="SLSQP", bounds=bounds,
                      constraints=_stable_recurrence(model.decay),
                      options={"maxiter": int(maxiter), "ftol": 1e-9})
    candidate = result.x
    candidate_score = objective(candidate)
    radius = _spectral_radius(model.decay, candidate) if np.isfinite(candidate).all() else np.inf
    accepted = bool(radius < 1 and np.isfinite(candidate_score * scale)
                    and candidate_score < initial_score - 1e-12)
    if accepted:
        noise = np.copysign(np.exp(candidate[3]), transition.noise[0, 0])
        refined = replace(model, transition=replace(transition, coef=candidate[:3, None].copy(),
                                                    noise=np.array([[noise]])))
        final_score, final_radius = candidate_score, radius
    else:
        if initial_radius >= 1:
            raise ValueError("unstable warm start and no stable multi-step improvement")
        refined = model
        final_score, final_radius = initial_score, initial_radius
    return refined, {
        "initial_crps": initial_score * scale, "final_crps": final_score * scale,
        "initial_spectral_radius": initial_radius, "spectral_radius": final_radius,
        "accepted": accepted, "success": bool(result.success), "iterations": int(result.nit),
        "status": int(result.status), "message": str(result.message),
        "leads": leads, "n_windows": len(observed),
    }
