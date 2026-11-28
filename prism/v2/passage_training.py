"""Refine scalar free rollouts against contact path and first-passage losses."""

from dataclasses import replace

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import approx_fprime, minimize
from scipy.special import expit

from prism.v2.labels import in_state
from prism.v2.multistep_memory import _checked_leads, _marginal_crps, _spectral_radius, _stable_recurrence
from prism.v2.rollout_training import training_arrays, validate_scalar_base


def hard_passage_probabilities(paths, *, threshold, direction, dwell, leads):
    """Probability of a fully confirmed first passage by each future lead."""
    paths = np.asarray(paths)
    if paths.ndim < 2 or paths.shape[-2] == 0 or not np.isfinite(paths).all() or not np.isfinite(threshold):
        raise ValueError("passage readout requires finite paths with a nonempty sample axis and finite threshold")
    leads = _checked_leads(leads, paths.shape[-1])
    if not 1 <= dwell <= leads[0]:
        raise ValueError("every deadline must permit the full dwell")
    states = in_state(paths, threshold, direction)
    completed = sliding_window_view(states, dwell, axis=-1).all(axis=-1)
    cumulative = np.logical_or.accumulate(completed, axis=-1)
    return cumulative[..., np.asarray(leads) - dwell].mean(axis=-2)


def paired_passage_brier(parameters, initial, directions, threshold, truth, innovations, *, decay,
                         leads, temperature, row_weights, lead_weights):
    """Brier surrogate for a two-frame dwell with independent innovation pairs."""
    memory, current = np.asarray(initial, dtype=float).T[:, :, None]
    directions = np.asarray(directions)[:, None]
    truth = np.asarray(truth)
    weights = np.asarray(row_weights)
    d_memory = np.zeros((*innovations.shape[1:], 4))
    d_current = np.zeros_like(d_memory)
    best = np.full(innovations.shape[1:], -np.inf)
    d_best = np.zeros_like(d_memory)
    a, b, intercept, log_scale = parameters
    scale = np.exp(log_scale)
    lead_indices = {lead: i for i, lead in enumerate(leads)}
    score, gradient = 0., np.zeros(4)
    for lead, noise in enumerate(innovations, 1):
        innovation = scale * noise
        following = a * memory + b * current + intercept + innovation
        d_following = a * d_memory + b * d_current
        d_following[..., 0] += memory
        d_following[..., 1] += current
        d_following[..., 2] += 1.
        d_following[..., 3] += innovation

        margin = directions * (following - threshold)
        d_margin = directions[..., None] * d_following
        if lead > 1:
            pair = np.minimum(last, margin)
            d_pair = np.where((margin < last)[..., None], d_margin, d_last)
            better = pair > best
            d_best = np.where(better[..., None], d_pair, d_best)
            best = np.maximum(best, pair)
        if lead in lead_indices:
            i = lead_indices[lead]
            probability = expit(best / temperature)
            sensitivity = (probability * (1 - probability) / temperature)[..., None] * d_best
            left = probability[:, ::2].mean(axis=1) - truth[:, i]
            right = probability[:, 1::2].mean(axis=1) - truth[:, i]
            d_left = sensitivity[:, ::2].mean(axis=1)
            d_right = sensitivity[:, 1::2].mean(axis=1)
            score += lead_weights[i] * (weights @ (left * right))
            gradient += lead_weights[i] * (weights @ (left[:, None] * d_right + right[:, None] * d_left))

        last, d_last = margin, d_margin
        memory = decay * memory + (1 - decay) * current
        d_memory = decay * d_memory + (1 - decay) * d_current
        current, d_current = following, d_following
    return float(score), gradient


def refine_passage_model(base, observed, future, confirmations, directions, *, log_threshold, path_leads,
                         event_leads, temperature, event_weight, pairs, seed, maxiter, event_lead_weights=None):
    """Train one shared recurrence with path CRPS and optional passage supervision."""
    validate_scalar_base(base)
    if not np.isfinite(log_threshold) or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("a finite log threshold and positive smoothing temperature are required")
    if not np.isfinite(event_weight) or event_weight < 0:
        raise ValueError("event weight must be nonnegative and finite")
    observed, future = np.asarray(observed), np.asarray(future)
    if future.ndim != 3:
        raise ValueError("expected complete training paths for passage refinement")
    horizon = future.shape[1]
    path_leads = _checked_leads(path_leads, horizon)
    event_leads = _checked_leads(event_leads, horizon)
    if event_leads[0] < 2:
        raise ValueError("the first passage deadline must permit two frames")
    confirmations, directions = np.asarray(confirmations), np.asarray(directions)
    if (confirmations.shape != (len(observed),) or directions.shape != confirmations.shape
            or confirmations.dtype.kind not in "iu" or not np.all((2 <= confirmations) & (confirmations <= horizon + 1))
            or not np.isin(directions, (-1, 1)).all()):
        raise ValueError("invalid training confirmation deadlines or event directions")
    leads = tuple(sorted(set(path_leads) | set(event_leads)))
    initial, targets, innovations, _ = training_arrays(base, observed, future, leads, pairs, seed, maxiter)
    targets = targets[:, [leads.index(lead) for lead in path_leads]]
    truth = confirmations[:, None] <= np.asarray(event_leads)
    groups = {sign: (directions == sign).sum() for sign in np.unique(directions)}
    weights = 1 / (len(groups) * np.array([groups[sign] for sign in directions]))
    if event_lead_weights is None:
        lead_weights = np.full(len(event_leads), .5 / max(1, len(event_leads) - 1))
        lead_weights[-1] = 1. - lead_weights[:-1].sum()
    else:
        lead_weights = np.asarray(event_lead_weights, dtype=float)
        total = lead_weights.sum()
        if (lead_weights.shape != (len(event_leads),) or np.any(lead_weights < 0)
                or not np.isfinite(total) or total <= 0):
            raise ValueError("confirmation weights must be nonnegative and aligned with the lead grid")
        lead_weights = lead_weights / total

    transition = base.transition
    mean, scale = transition.mean[0], transition.scale[0]
    sign = np.sign(transition.noise[0, 0])
    theta = np.r_[transition.coef[:, 0], np.log(abs(transition.noise[0, 0]))]
    innovations = sign * innovations[:event_leads[-1]]

    def path_score(parameters):
        return _marginal_crps(parameters, decay=base.decay, initial_state=initial, targets=targets, leads=path_leads)

    def event_score(parameters):
        return paired_passage_brier(parameters, initial, directions, (log_threshold - mean) / scale, truth, innovations,
                                    decay=base.decay, leads=event_leads, temperature=temperature / scale,
                                    row_weights=weights, lead_weights=lead_weights)

    initial_path = path_score(theta)
    initial_event, _ = event_score(theta)
    multiplier = event_weight * initial_path / max(initial_event, 1e-12)

    def objective(parameters):
        value = path_score(parameters)
        gradient = approx_fprime(parameters, path_score, 1e-7)
        if multiplier:
            event, derivative = event_score(parameters)
            value += multiplier * event
            gradient += multiplier * derivative
        return value, gradient

    limits = [1., 1., .25, 2.]
    start_score = initial_path + multiplier * initial_event
    result = minimize(objective, theta, jac=True, method="SLSQP", constraints=_stable_recurrence(base.decay),
                      bounds=list(zip(theta - limits, theta + limits, strict=True)),
                      options={"maxiter": int(maxiter), "ftol": 1e-9})
    final = result.x
    radius = _spectral_radius(base.decay, final)
    improved = bool(radius < 1 and np.isfinite(result.fun) and result.fun < start_score - 1e-12)
    if not improved:
        final = theta
        radius = _spectral_radius(base.decay, theta)
    refined = replace(base, transition=replace(transition, coef=final[:3, None].copy(),
                                               noise=np.array([[sign * np.exp(final[3])]])))
    return refined, dict(initial_log_distance_crps=float(initial_path * scale),
                         final_log_distance_crps=float(path_score(final) * scale),
                         initial_soft_brier=initial_event, final_soft_brier=event_score(final)[0],
                         training_seed=int(seed), independent_pairs=int(pairs), n_windows=len(observed),
                         event_multiplier=float(multiplier), lead_weights=lead_weights.tolist(),
                         spectral_radius=radius, accepted=improved, converged=bool(result.success),
                         iterations=int(result.nit), message=str(result.message))


def mix_scalar_refinement(base, refined, fraction):
    """Scale a fitted correction in drift and log-noise units with common draws."""
    validate_scalar_base(base)
    validate_scalar_base(refined)
    old, new = base.transition, refined.transition
    if (base.decay != refined.decay or base.observed_frames != refined.observed_frames
            or not np.array_equal(old.mean, new.mean) or not np.array_equal(old.scale, new.scale)):
        raise ValueError("scalar correction requires the same initialization and coordinate system")
    ratio = new.noise[0, 0] / old.noise[0, 0]
    if not np.isfinite(fraction) or not 0 <= fraction <= 1 or ratio <= 0:
        raise ValueError("scalar correction requires a fraction in [0,1] and a common innovation sign")
    return replace(base, transition=replace(old, coef=old.coef+fraction*(new.coef-old.coef), noise=old.noise*ratio**fraction))


def transfer_scalar_refinement(base, refined, augmented):
    """Transfer a raw target correction to coordinate zero of a coupled recurrence."""
    validate_scalar_base(base)
    validate_scalar_base(refined)
    old, new, coupled = base.transition, refined.transition, augmented.transition
    if (base.decay != refined.decay or base.decay != augmented.decay
            or base.observed_frames != refined.observed_frames or base.observed_frames != augmented.observed_frames
            or not np.array_equal(old.mean, new.mean) or not np.array_equal(old.scale, new.scale)):
        raise ValueError("scalar refinement must keep the same observation, decay and coordinate system")
    d = coupled.mean.size
    if (coupled.history != 2 or coupled.coef.shape != (2 * d + 1, d) or coupled.noise.shape != (d, d)
            or d < 2 or not all(np.isfinite(a).all() for a in (coupled.mean, coupled.scale, coupled.coef, coupled.noise))
            or np.any(coupled.scale <= 0)):
        raise ValueError("expected a finite coupled streaming model with a target and auxiliary coordinate")
    delta = (new.coef - old.coef)[:, 0]
    coef, noise = coupled.coef.copy(), coupled.noise.copy()
    coef[[0, d], 0] += delta[:2]
    coef[-1, 0] += (old.scale[0] * delta[2] + delta[:2].sum() * (coupled.mean[0] - old.mean[0])) / coupled.scale[0]
    noise[0] *= abs(new.noise[0, 0] / old.noise[0, 0])
    update = np.concatenate((np.eye(d) * augmented.decay, np.eye(d) * (1 - augmented.decay)), axis=1)
    drift = np.concatenate((update, coef[:-1].T))
    if np.max(np.abs(np.linalg.eigvals(drift))) >= 1:
        raise ValueError("transferring the scalar refinement makes the coupled drift unstable")
    return replace(augmented, transition=replace(coupled, coef=coef, noise=noise))
