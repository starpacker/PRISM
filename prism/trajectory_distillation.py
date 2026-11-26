"""Train a path mixture against cross-fitted endpoint distributions."""

import torch

from prism.mixture_calibration import event_probability, expected, hard_event
from prism.regime_rollout import CONTINUOUS


def hard_forward_event(path, task, temperature):
    """Use the scored dwell indicator in the forward pass and local smooth gradients."""
    smooth = event_probability(path, task, temperature)
    return hard_event(path, task).to(path.dtype) + (smooth - smooth.detach())


def teacher_loss(path, task, weights, scale_by_task, target, temperature):
    """Energy distance for a continuous endpoint and squared soft-label error for an event."""
    continuous = torch.isin(task, task.new_tensor(CONTINUOUS))
    scale = scale_by_task[task].clamp_min(.025)
    samples = path[:, :, -1, 0]
    naive = expected((samples[:, :, None] - target[:, None]).abs().mean(-1), weights)
    dispersion = ((samples[:, None] - samples[:, :, None]).abs() * weights[:, None] * weights[:, :, None]).sum((1,2))
    teacher_dispersion = (target[:, None] - target[:, :, None]).abs().mean((1,2))
    energy = (naive - .5 * (dispersion + teacher_dispersion)) / scale

    probability = expected(hard_forward_event(path, task, temperature), weights)
    brier = (probability - target[:, 0]).square()
    return torch.where(continuous, energy, brier)


def endpoint_draws(path, task, lead):
    """Read a physical endpoint or a confirmed event within the generated prefix."""
    continuous = torch.isin(task, task.new_tensor(CONTINUOUS))
    event = hard_event(path[:, :, :lead+1], task)
    return torch.where(continuous[:, None],path[:, :, lead, 0],event.to(path.dtype))


def event_prefix_loss(path,truth,task,weights,leads,temperature):
    """Match hard cumulative event counts before the endpoint using smooth gradients."""
    continuous=torch.isin(task,task.new_tensor(CONTINUOUS))
    losses=[]
    for lead in leads:
        sample=hard_forward_event(path[:,:,:lead+1],task,temperature)
        value=hard_event(truth[:,None,:lead+1],task)[:,0].to(path.dtype)
        loss=(expected(sample,weights)-value).square().masked_fill(continuous,0.)
        losses.append(loss)
    return torch.stack(losses,dim=1).mean()
