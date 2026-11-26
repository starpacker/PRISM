"""Proper losses on intact regime-mixture paths and their state transitions."""

import torch
import torch.nn.functional as F

from prism.regime_rollout import CONTINUOUS


def state_margins(path, task):
    """Signed physical distance from each task's registered state threshold."""
    code = task[:, None, None, None]
    ordinary = path - .25
    contact = path - .8
    direction = torch.where(contact[:, :, :1] < 0., 1., -1.)
    contact = contact * direction
    return torch.where(code == 5, contact, torch.where(code == 9, -ordinary, ordinary))


def hard_states(path, task):
    code = task[:, None, None, None]
    contact = (path < .8) != (path[:, :, :1] < .8)
    return torch.where(code == 5, contact, torch.where(code == 9, path < .25, path >= .25))


def event_probability(path, task, temperature):
    """Smooth three-frame dwell, including strict A-before-B ordering."""
    margins = state_margins(path, task)[:, :, 1:]
    windows = margins.unfold(2, 3, 1).amin(-1)
    independent = (windows[..., 0].amax(-1) / temperature).sigmoid()
    # Absence through the current step is required for B, enforcing strict order.
    a, b = (windows / temperature).sigmoid().unbind(-1)
    first_a = F.pad((1. - a).cumprod(-1)[..., :-1], (1, 0), value=1.) * a
    a_before_b = (first_a * (1. - b).cumprod(-1)).sum(-1)
    return torch.where((task == 8)[:, None], a_before_b, independent)


def transitions(path, task, temperature):
    """Entry and exit scores at each of the 16 future steps."""
    if temperature is None:
        states = hard_states(path, task)
        before, after = states[:, :, :-1], states[:, :, 1:]
        return ~before & after, before & ~after
    margins = state_margins(path, task)
    before, after = margins[:, :, :-1], margins[:, :, 1:]
    entered = (torch.minimum(-before, after) / temperature).sigmoid()
    exited = (torch.minimum(before, -after) / temperature).sigmoid()
    return entered, exited


def mixture_crps(samples, truth, weight):
    """Compute E|X−y| − 0.5 E|X−X'| under arbitrary normalized draw weights."""
    expand = (*weight.shape, *([1] * (samples.ndim - 2)))
    first = ((samples - truth[:, None]).abs() * weight.reshape(expand)).sum(1)
    pair = (samples.unsqueeze(2) - samples.unsqueeze(1)).abs()
    w = weight.unsqueeze(2) * weight.unsqueeze(1)
    return first - .5 * (pair * w.reshape(*w.shape, *([1] * (samples.ndim - 2)))).sum((1, 2))


def expected(values, weights):
    return (values * weights.reshape(*weights.shape, *([1] * (values.ndim - 2)))).sum(1)


def calibration_terms(path, truth, task, weights, stats, temperature):
    """Return per-case path, endpoint, event and separate entry/exit losses."""
    continuous = torch.isin(task, task.new_tensor(CONTINUOUS))
    scale = stats[task, 1].clamp_min(.025)
    future = path[:, :, 1:] / scale[:, None, None]
    target = truth[:, 1:] / scale[:, None]
    path_loss = mixture_crps(future, target, weights).mean((1, 2))
    endpoint_loss = mixture_crps(future[:, :, -1, 0:1], target[:, -1, 0:1], weights).squeeze(-1)
    truth_paths = truth[:, None]
    actual = hard_event(truth_paths, task)[:, 0].to(path.dtype)
    probability = expected(event_probability(path, task, temperature), weights)
    event_loss = (probability - actual).square().masked_fill(continuous, 0.)
    pred_state = expected((state_margins(path, task)[:, :, 1:] / temperature).sigmoid(), weights)
    target_state = hard_states(truth_paths, task)[:, 0, 1:].to(path.dtype)
    state_loss = (pred_state - target_state).square().mean((1, 2)).masked_fill(continuous, 0.)
    draw_in, draw_out = transitions(path, task, temperature)
    true_in, true_out = transitions(truth_paths, task, None)
    # The prefix counts distinguish an extra switch from a correctly timed one.
    transit = []
    for estimate, label in ((draw_in, true_in), (draw_out, true_out)):
        diff = expected(estimate, weights) - label[:, 0].to(path.dtype)
        loss = diff.square().mean((1, 2)) + .25 * diff.cumsum(1).square().mean((1, 2))
        transit.append(loss.masked_fill(continuous, 0.))
    return path_loss, endpoint_loss.masked_fill(~continuous, 0.), event_loss, state_loss, *transit


def hard_event(path, task):
    states = hard_states(path, task)[:, :, 1:]
    dwell = states.unfold(2, 3, 1).all(-1)
    a, b = dwell.unbind(-1)
    ticks = torch.arange(a.shape[-1], device=a.device)
    onset_a = torch.where(a, ticks, len(ticks)).amin(-1)
    onset_b = torch.where(b, ticks, len(ticks)).amin(-1)
    return torch.where((task == 8)[:, None], onset_a < onset_b, a.any(-1))
