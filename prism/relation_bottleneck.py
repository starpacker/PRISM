"""Compress selected atomic relations into a state for shared free dynamics."""

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from prism.atom_model import _mlp
from prism.peptide_neighborhoods import BACKBONE, peptide_angles, peptide_motifs, role_for
from prism.sparse_anchors import standardized_state

MAX_DIMENSION = 64
FEATURES = (3, 3, 3)
TARGET_DIMENSION = 3 * sum(FEATURES)


def oxygen_nitrogen_pairs(xyz, reference, elem, names, resid, role, index):
    """Collect unique selected static-near O–N pairs and their exact frame lengths."""
    same = index[:, :, None] == index[:, None, :]
    first = (index >= 0) & ~same.tril(-1).any(-1)
    n_name, n_elem = BACKBONE[0]
    o_name, o_elem = BACKBONE[-1]
    oxygen = first & (names == o_name) & (elem == o_elem)
    nitrogen = first & (names == n_name) & (elem == n_elem)
    native = torch.cdist(reference, reference, compute_mode="donot_use_mm_for_euclid_dist")
    separation = (resid[:, :, None] - resid[:, None, :]).abs()
    possible = oxygen[:, :, None] & nitrogen[:, None, :] & (separation >= 3) & (native < .36)
    possible = possible.flatten(1)
    count = max(1, int(possible.sum(1).max()))
    order = torch.arange(possible.shape[1], device=xyz.device, dtype=xyz.dtype)
    rank = -order.expand_as(possible)
    value, packed = rank.masked_fill(~possible, -torch.inf).topk(count)
    known = value.isfinite()
    acceptor = packed // index.shape[-1]
    donor = packed % index.shape[-1]
    b = torch.arange(len(index), device=xyz.device)[:, None]
    static = native[b, acceptor, donor][:, None].expand(-1, xyz.shape[1], -1)
    exact = xyz.transpose(1, 2)
    length = (exact[b, acceptor] - exact[b, donor]).norm(dim=-1).transpose(1, 2)
    distance = torch.stack((length, static, ((.36-length)*45.).sigmoid()), dim=-1)
    return distance.masked_fill(~known[:, None, :, None], 0.), known, role[b, acceptor]


def relation_target(values, known, role):
    """Pool only observable targets by operand, with explicit masks for missing roles."""
    by_role = (F.one_hot(role, 3).bool() & known[:, :, None]).transpose(1, 2)
    counts = by_role.sum(-1)
    weighted = by_role[:, None].to(values.dtype) @ values
    target = weighted / counts[:, None, :, None].clamp_min(1)
    mask = (counts > 0)[:, :, None].expand(-1, -1, values.shape[-1])
    return target.flatten(2), mask.flatten(1)


@dataclass
class RelationEvidence:
    groups: tuple

    def targets(self):
        summaries = []
        masks = []
        for feature, valid, role in self.groups:
            target, mask = relation_target(feature, valid, role)
            summaries.append(target)
            masks.append(mask)
        return torch.cat(summaries, dim=-1), torch.cat(masks, dim=-1)


def gather_relations(xyz, ref, elem, names, resid, role, index):
    xyz = xyz.flatten(2, 3)
    ref, elem, names, resid, role, index = (x.flatten(1, 2) for x in
                                         (ref, elem, names, resid, role, index))
    motifs = peptide_motifs(ref, elem.masked_fill(index < 0, -1), names, resid)
    measured, known = peptide_angles(xyz, motifs)
    static, _ = peptide_angles(ref[:, None], motifs)
    region = role_for(motifs, role)
    phase = measured.unflatten(-1, (2, 2))
    reference = static.unflatten(-1, (2, 2))
    displacement = 1. - (phase * reference).sum(-1)
    torsion = torch.cat((phase, displacement[..., None]), dim=-1)
    phase_groups = tuple((torsion[:, :, :, i], known[:, :, i], region) for i in range(2))
    distance, valid, source = oxygen_nitrogen_pairs(xyz, ref, elem, names, resid, role, index)
    d, d0, contact = distance.unbind(-1)
    bond = torch.stack((5.*(d-.36), 5.*(d-d0), contact), dim=-1)
    return RelationEvidence((*phase_groups, (bond, valid, source)))


class RelationBottleneck(nn.Module):
    """Retain a task-conditioned mixture of selected relations in each projected frame."""

    def __init__(self, base, dimension, prior_mean, prior_scale):
        super().__init__()
        if not 2 < dimension <= MAX_DIMENSION:
            raise ValueError("Unsupported relation bottleneck dimension")
        self.base = base.requires_grad_(False)
        self.dimension = dimension
        self.width = base.width
        self.register_buffer("prior_mean", prior_mean.detach().clone())
        self.register_buffer("prior_scale", prior_scale.detach().clone())
        channels = 12
        self.tokens = nn.ModuleList(_mlp(self.width + n + 3, 48, channels) for n in FEATURES)
        self.attention = nn.ModuleList(nn.Linear(channels, 1) for _ in FEATURES)
        self.residual = _mlp(len(prior_mean)+2 + self.width + 9*(channels+1), 96, MAX_DIMENSION)
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    @property
    def observable(self):
        return self.base.observable

    def read(self, z, task):
        return z[..., :2]

    def prompt(self, task):
        return self.base.base.anchor.prompt(task)

    def prior(self, z, task):
        return standardized_state(self.base.read(z, task), z[..., 2:], self.prior_mean, self.prior_scale)

    def project_prior(self, geometry):
        return self.prior(self.base(*geometry), geometry[-1])

    def combine(self, prior, geometry):
        task = geometry[-1]
        use = self.base.active[task]
        baseline = F.pad(prior, (0, max(0,self.dimension-prior.shape[-1])))[..., :self.dimension]
        if not use.any():
            return baseline, None
        evidence = gather_relations(*(v[use] for v in geometry[:-1]))
        prompt = self.prompt(task[use])
        frames = prior.shape[1]
        pools = []
        for net, weighting, (values, valid, role) in zip(self.tokens, self.attention, evidence.groups, strict=True):
            roles = F.one_hot(role, 3)
            p = prompt[:, None, None].expand(-1, frames, values.shape[2], -1)
            x = torch.cat((values, roles[:, None].expand(-1,frames,-1,-1).to(values.dtype), p), dim=-1)
            token = net(x)
            occupied = (roles.bool() & valid[:, :, None]).transpose(1, 2)
            weight = weighting(token).squeeze(-1)[:, :, None]
            weight = weight.masked_fill(~occupied[:, None], torch.finfo(weight.dtype).min).softmax(-1)
            pool = (weight * occupied[:, None]) @ token
            counts = occupied.sum(-1).log1p()[:, None, :, None].expand(-1,frames,-1,-1)
            pools.append(torch.cat((pool, counts), dim=-1).flatten(2))
        correction = self.residual(torch.cat((prior[use], prompt[:, None].expand(-1,frames,-1), *pools), dim=-1))
        state = baseline.clone()
        state[use] = baseline[use] + correction[..., :self.dimension]
        return state, evidence

    def forward(self, xyz, ref, elem, names, resid, role, index, task, *, describe=False):
        geometry = (xyz, ref, elem, names, resid, role, index, task)
        before = self.base(*geometry, describe=describe)
        latent = before[0] if describe else before
        state, _ = self.combine(self.prior(latent, task), geometry)
        return (state, *before[1:]) if describe else state


class RelationTrainingHeads(nn.Module):
    """Decode exact geometry and cross-fitted training probabilities from bottleneck states."""

    def __init__(self, width):
        super().__init__()
        self.geometry = _mlp(MAX_DIMENSION-2 + width, 96, TARGET_DIMENSION)
        self.predictive = _mlp(3*(MAX_DIMENSION-2) + width + 2, 96, 1)

    def forward(self, state, prompt, temperature, origin):
        width = MAX_DIMENSION - state.shape[-1]
        latent = F.pad(state[..., 2:], (0, width))
        geom = self.geometry(torch.cat((latent, prompt[:, None].expand(-1,state.shape[1],-1)), dim=-1))
        context = torch.stack(((temperature-400.)/100., origin/100.), dim=-1)
        prediction = self.predictive(torch.cat((latent[:, :3].flatten(1), prompt, context), dim=-1))
        return geom, prediction.squeeze(-1)


def relation_reconstruction(estimate, evidence):
    target, visible = evidence.targets()
    weight = visible[:, None].to(estimate.dtype)
    residual = F.smooth_l1_loss(estimate, target, reduction="none")
    delta = F.smooth_l1_loss(estimate[:, :3].diff(dim=1), target[:, :3].diff(dim=1), reduction="none")
    return ((residual * weight).sum() / (weight.sum()*estimate.shape[1]).clamp_min(1),
            (delta * weight).sum() / (weight.sum()*2).clamp_min(1))
