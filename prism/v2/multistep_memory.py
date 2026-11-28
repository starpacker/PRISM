"""Refine streaming forecasts on free-rollout Gaussian marginal CRPS."""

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
    return _gaussian_rollout_crps(matrix, intercept, innovation, 1, initial_state, targets, leads)


def _gaussian_rollout_crps(matrix, intercept, innovation, coordinate, initial_state, targets, leads):
    propagation = np.eye(len(matrix))
    offset = np.zeros(len(matrix))
    covariance = np.zeros_like(matrix)
    weights, shifts, deviations = [], [], []
    for lead in range(1, leads[-1] + 1):
        propagation = matrix @ propagation
        offset = matrix @ offset + intercept
        covariance = matrix @ covariance @ matrix.T + innovation
        if lead in leads:
            weights.append(propagation[coordinate].copy())
            shifts.append(offset[coordinate])
            deviations.append(np.sqrt(covariance[coordinate, coordinate]))
    residuals = initial_state @ np.asarray(weights).T + shifts - targets
    z = residuals / deviations
    scores = residuals * (2 * ndtr(z) - 1) + np.asarray(deviations) * (
        np.sqrt(2 / np.pi) * np.exp(-0.5 * z**2) - 1 / np.sqrt(np.pi)
    )
    return float(scores.mean())


def _checked_leads(leads, horizon):
    if not leads or any(not isinstance(x, Integral) or isinstance(x, bool)
                        or not 1 <= x <= horizon for x in leads) or len(set(leads)) != len(leads):
        raise ValueError("leads must be distinct positive integers within the supplied future")
    return tuple(sorted(map(int, leads)))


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
    leads = _checked_leads(leads, future.shape[1])
    if not np.isfinite(observed).all() or not np.isfinite(future).all():
        raise ValueError("observed and future must be finite")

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


def refine_coupled_target(
    model: StreamingMemory,
    observed: np.ndarray,
    future: np.ndarray,
    *,
    target: int,
    leads: tuple[int, ...],
    maxiter: int,
) -> tuple[StreamingMemory, dict]:
    """Refine one target in a coupled rollout on an aligned (windows, leads) future.

    The objective evolves all modeled coordinates and their joint innovation
    covariance. Only the target's drift equation and innovation scale are fit
    here. Auxiliary equations, standardization and recurrent size stay fixed.
    """
    transition = model.transition
    d = transition.mean.size
    if (d < 2 or transition.history != 2 or transition.mean.shape != (d,)
            or transition.scale.shape != (d,) or transition.coef.shape != (2 * d + 1, d)
            or transition.noise.shape != (d, d)):
        raise ValueError("refinement requires a coupled streaming transition")
    if not isinstance(target, Integral) or isinstance(target, bool) or not 0 <= target < d:
        raise ValueError("target must index one coordinate of the coupled transition")
    if (not all(np.isfinite(x).all() for x in (transition.mean, transition.scale,
                                               transition.coef, transition.noise))
            or np.any(transition.scale <= 0) or not np.any(transition.noise[target])
            or not 0 < model.decay < 1):
        raise ValueError("refinement requires finite parameters and a valid scale and decay")
    if not isinstance(maxiter, Integral) or isinstance(maxiter, bool) or maxiter < 1:
        raise ValueError("maxiter must be a positive integer")
    observed, future = (np.asarray(values, dtype=float) for values in (observed, future))
    if observed.ndim != 3 or observed.shape[1:] != (model.observed_frames, d) or not len(observed):
        raise ValueError("observed must contain complete coupled histories")
    if future.ndim != 2 or future.shape[0] != len(observed):
        raise ValueError("future must contain target trajectories aligned with observed")
    leads = _checked_leads(leads, future.shape[1])
    if not np.isfinite(observed).all() or not np.isfinite(future).all():
        raise ValueError("observed and future must be finite")

    standardized = (observed - transition.mean) / transition.scale
    summary = discounted_past(standardized.swapaxes(0, 1), model.decay)[-1]
    initial_state = np.concatenate((summary, standardized[:, -1]), axis=1)
    scale = float(transition.scale[target])
    targets = (future[:, np.asarray(leads) - 1] - transition.mean[target]) / scale
    eye = np.eye(d)
    matrix = np.block([[model.decay * eye, (1 - model.decay) * eye],
                       [transition.coef[:d].T, transition.coef[d:2*d].T]])
    intercept = np.r_[np.zeros(d), transition.coef[-1]]
    innovation = np.zeros_like(matrix)
    innovation[d:, d:] = transition.noise @ transition.noise.T
    coordinate = d + target
    initial = np.r_[transition.coef[:, target], 0.0]

    def drift(parameters):
        updated = matrix.copy()
        updated[coordinate] = parameters[:-2]
        return updated

    def radius(parameters):
        if not np.isfinite(parameters).all():
            return np.inf
        return float(np.max(np.abs(np.linalg.eigvals(drift(parameters)))))

    def objective(parameters):
        shift = intercept.copy()
        shift[coordinate] = parameters[-2]
        covariance = innovation.copy()
        multiplier = np.exp(parameters[-1])
        covariance[coordinate] *= multiplier
        covariance[:, coordinate] *= multiplier
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return _gaussian_rollout_crps(drift(parameters), shift, covariance, coordinate,
                                          initial_state, targets, leads)

    initial_score, initial_radius = objective(initial), radius(initial)
    if not np.isfinite(initial_score * scale):
        raise ValueError("initial coupled multi-step objective is nonfinite")
    start = initial.copy()
    if initial_radius > _RADIUS_LIMIT:
        start[:-2] = 0
    if radius(start) > _RADIUS_LIMIT:
        raise ValueError("cannot stabilize the warm start with the auxiliary equations fixed")
    max_intercept = max(10, abs(initial[-2]) + 3)
    result = minimize(objective, start, method="SLSQP",
                      bounds=[(None, None)] * (2 * d) + [(-max_intercept, max_intercept), (-8., 8.)],
                      constraints={"type": "ineq", "fun": lambda p: _RADIUS_LIMIT - radius(p)},
                      options={"maxiter": int(maxiter), "ftol": 1e-9})
    candidate = result.x
    candidate_score, candidate_radius = objective(candidate), radius(candidate)
    accepted = bool(candidate_radius < 1 and np.isfinite(candidate_score * scale)
                    and candidate_score < initial_score - 1e-12)
    if accepted:
        coef, noise = transition.coef.copy(), transition.noise.copy()
        coef[:, target] = candidate[:-1]
        noise[target] *= np.exp(candidate[-1])
        refined = replace(model, transition=replace(transition, coef=coef, noise=noise))
        final_score, final_radius = candidate_score, candidate_radius
    else:
        if initial_radius >= 1:
            raise ValueError("unstable warm start and no stable multi-step improvement")
        refined, final_score, final_radius = model, initial_score, initial_radius
    return refined, {
        "initial_crps": initial_score * scale, "final_crps": final_score * scale,
        "initial_spectral_radius": initial_radius, "spectral_radius": final_radius,
        "accepted": accepted, "success": bool(result.success), "iterations": int(result.nit),
        "status": int(result.status), "message": str(result.message),
        "target_coordinate": int(target), "leads": leads, "n_windows": len(observed),
    }
