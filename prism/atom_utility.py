"""Development-only paired map utility supervision. No dependency at inference."""

import torch
import torch.nn.functional as F


def _standardize(scores):
    valid = scores.isfinite()
    finite = scores.masked_fill(~valid, 0.)
    count = valid.sum(-1, keepdim=True).clamp_min(1)
    centered = (finite - finite.sum(-1, keepdim=True) / count).masked_fill(~valid, 0.)
    spread = (centered.square().sum(-1, keepdim=True) / count + .01).sqrt()
    return (centered / spread).masked_fill(~valid, -torch.inf)


def _candidate(scores, k):
    n = scores.shape[-1]
    values, ix = scores.topk(min(k,n), dim=-1)
    ordered = ix.masked_fill(~values.isfinite(), n).sort(-1).values
    return F.pad(ordered.masked_fill(ordered == n, -1), (0, max(0,k-n)), value=-1)


@torch.no_grad()
def propose_maps(scores, xyz, role, k):
    """Matched budget. One noisy learned route, one independently perturbed route.

    The challenger samples a slot-specific A/B operand and a signed proximity
    bias. This offers both local and distal atoms; the label never chooses them.
    """
    scores = _standardize(scores)
    b, slots, _ = scores.shape
    noise = torch.rand((2,*scores.shape), device=scores.device, dtype=scores.dtype)
    noise = -(-noise.clamp(1e-6,1-1e-6).log()).log()
    a = _candidate(scores + .8*noise[0], k)
    operand = torch.randint(1,3,(b,slots,1),device=role.device)
    mask = (role[:,None] == operand) & scores.isfinite()
    ref_id = mask.to(torch.int32).argmax(-1)
    batch = torch.arange(b,device=role.device)[:,None]
    ref_xyz = xyz[:,-1][batch,ref_id]
    distance = torch.linalg.vector_norm(xyz[:,-1,None] - ref_xyz[:,:,None], dim=-1)
    bias = mask.to(scores.dtype) + (-distance).exp() * mask.any(-1,keepdim=True)
    strength = torch.rand((b,slots,1),device=scores.device,dtype=scores.dtype)*6.-2.
    return a, _candidate(scores + strength*bias + .8*noise[1], k)


def _cost(pred, target, task):
    count = pred.shape[-1]
    sorted_pred = pred.sort(-1).values
    rank = torch.arange(count, device=pred.device,dtype=pred.dtype)
    spread = (sorted_pred * (2*rank+1-count)).sum(-1) / count**2
    crps = (pred-target[:,None]).abs().mean(-1) - spread
    binary = (pred.sigmoid().mean(-1) - target).square()
    continuous = (task <= 2) | (task == 4)
    return torch.where(continuous,crps,binary)


@torch.no_grad()
def paired_costs(model, inputs, target, a, b, horizon, draws, static):
    """Evaluate clamped maps with common random numbers and stopped gradients."""
    device = inputs[0].device
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        pa = model(*inputs, horizon=horizon, draws=draws, intervention=a, **static)[0]
    pb = model(*inputs, horizon=horizon, draws=draws, intervention=b, **static)[0]
    return _cost(pa,target,inputs[4]), _cost(pb,target,inputs[4])


def preference_loss(scores, a, b, cost_a, cost_b, *, temperature=.12):
    normalized = _standardize(scores)

    def support_score(index):
        valid = index >= 0
        chosen = normalized.gather(-1,index.clamp_min(0)).masked_fill(~valid,0.)
        return (chosen.sum(-1) / valid.sum(-1).clamp_min(1)).mean(-1)

    with torch.no_grad():
        relative = (cost_b-cost_a) / (.025 + .5*(cost_a+cost_b))
        preference = (relative / temperature).sigmoid()
        confidence = (2*preference - 1).abs()
    logits = support_score(a) - support_score(b)
    loss = (F.binary_cross_entropy_with_logits(logits,preference,reduction="none") * confidence).mean()
    stats = {"utility_contrast": relative.abs().mean().detach(),
             "utility_confidence": confidence.mean().detach(),
             "utility_agreement": ((logits > 0) == (relative > 0)).float().mean().detach()}
    return loss,stats


def utility_ranking_loss(model, inputs, target, *, reference=None, names=None, horizon=16,
                         draws=2, return_stats=False):
    """Supply a scalar development target per case in the training loss units.

    Continuous inputs are training-standardized. Binary inputs are 0/1 labels.
    The loss fits the router to relative utility under the current frozen
    predictor and two stochastic, label-independent, same-budget maps.
    """
    if not model.training or model.mode == "wide":
        raise ValueError("utility ranking requires a training-mode sparse model")
    xyz,elem,resid,role,task,_ = inputs
    static = {k:v for k,v in (("reference",reference),("names",names)) if v is not None}
    if hasattr(model,"route_scores"):
        scores = model.route_scores(inputs, **static)
    else:
        if static:
            raise ValueError("original atom model does not accept reference/name covariates")
        prompt = model._prompt(task)
        if model.mode == "universal":
            prompt, role = torch.zeros_like(prompt), torch.zeros_like(role)
        scores = model.router(xyz,elem,resid,role,prompt)
    candidate_role = torch.zeros_like(role) if model.mode == "universal" else role
    a,b = propose_maps(scores.detach(),xyz,candidate_role,model.k)
    ca,cb = paired_costs(model,inputs,target.detach(),a,b,horizon,draws,static)
    loss,stats = preference_loss(scores,a,b,ca,cb)
    return (loss,stats) if return_stats else loss
