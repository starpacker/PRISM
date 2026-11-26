"""Training objectives for the physical behavior of each sampled regime."""

import torch
import torch.nn.functional as F

from prism.mixture_calibration import event_probability, mixture_crps, state_margins
from prism.regime_rollout import CONTINUOUS, first_dwell, longest_dwell


def labeled_paths(paths,labels):
    """Extract the branch assigned by a measured training path."""
    return paths.reshape(len(paths),4,-1,*paths.shape[2:])[torch.arange(len(paths),device=paths.device),labels]


def confirmation_cdf(path,task,leads,temperature):
    """Three-frame event confirmation, with smooth gradients at each supplied lead."""
    b,draws,time,channels=path.shape
    first=first_dwell(path.reshape(-1,time,channels),task.repeat_interleave(draws)).reshape(b,draws)
    steps=task.new_tensor(leads)
    exact=(first[...,None]>0)&(first[...,None]+2<=steps)
    windows=state_margins(path,task)[:,:,1:].unfold(2,3,1).amin(-1)
    ordinary=(windows[...,0].cummax(dim=-1).values/temperature).sigmoid()
    a,b=(windows/temperature).sigmoid().unbind(-1)
    prior_a=F.pad((1.-a).cumprod(-1)[...,:-1],(1,0),value=1.)
    ordered=(a*prior_a*(1.-b).cumprod(-1)).cumsum(-1)
    smooth=torch.where((task==8)[:,None,None],ordered,ordinary)[...,steps-3]
    return exact.to(path.dtype)+(smooth-smooth.detach())


def dwell_survival(path,task,lengths,temperature):
    """Probability that the longest qualifying run reaches each supplied length."""
    b,draws,time,channels=path.shape
    longest=longest_dwell(path.reshape(-1,time,channels),task.repeat_interleave(draws)).reshape(b,draws)
    exact=longest[...,None] >= task.new_tensor(lengths)
    margins=state_margins(path,task)[:,:,1:,0]
    smooth=torch.stack([(margins.unfold(-1,length,1).amin(-1).amax(-1)/temperature).sigmoid()
                        for length in lengths],dim=-1)
    valid_order=event_probability(path,task,temperature)
    smooth=torch.where((task==8)[:,None,None],smooth*valid_order[...,None],smooth)
    return exact.to(path.dtype)+(smooth-smooth.detach())


def component_balance(task,labels):
    """Limit the domination of abundant regimes in the conditional path loss."""
    counts=torch.bincount(task*4+labels,minlength=40).reshape(10,4)
    frequency=counts[task,labels]/counts.sum(-1)[task].clamp_min(1)
    return (.5*frequency.rsqrt()).clamp(.65,2.75)


def component_loss(paths,truth,task,labels,scale,rareness,leads,lengths,temperature):
    """Score actual physical, passage-time and dwell distributions within a branch."""
    selected=labeled_paths(paths,labels)
    b,draws=selected.shape[:2]
    equal=paths.new_full((b,draws),1./draws)
    scale=scale[:,None,None].clamp_min(.025)
    physical=mixture_crps(selected[:,:,1:]/scale[:,None],truth[:,1:]/scale,equal).mean((1,2))
    observed=truth[:,None]
    events=~torch.isin(task,task.new_tensor(CONTINUOUS))
    cdf=confirmation_cdf(selected,task,leads,temperature).mean(1)
    cdf_truth=confirmation_cdf(observed,task,leads,temperature)[:,0]
    dwell=dwell_survival(selected,task,lengths,temperature).mean(1)
    dwell_truth=dwell_survival(observed,task,lengths,temperature)[:,0]
    temporal=(cdf-cdf_truth).square().mean(-1).masked_fill(~events,0.)
    sustain=(dwell-dwell_truth).square().mean(-1).masked_fill(~events,0.)
    return (torch.stack((physical,temporal,sustain),dim=-1)*rareness[:,None]).mean(0)
