"""Learn virtual anchors from exact coordinates on a hard, task-selected support."""

import math

import torch
from torch import nn
import torch.nn.functional as F

from prism.atom_model import TASK_EXPRESSIONS, _atom_static, _mlp
from prism.relational_rollout import _choose, canonical_roles


def expand_slots(index, scores, capacity):
    """Keep a selected prefix and fill the remaining budget from learned scores."""
    extra = capacity - index.shape[-1]
    if extra < 0:
        raise ValueError("Expansion cannot remove members of the original support")
    if extra == 0:
        return index
    used = torch.zeros_like(scores).scatter_add_(
        -1, index.clamp_min(0), (index >= 0).to(scores.dtype)
    ) > 0
    suffix = _choose(scores.masked_fill(used, -torch.inf), extra, 0.)
    return torch.cat((index, suffix), -1)


class AnchorGeometry(nn.Module):
    """Independent-frame encoder with learned, permutation-invariant virtual points."""

    def __init__(self, dimension, width=48, anchors_per_slot=3):
        super().__init__()
        slots, heads = 4, 2
        symbols = sorted({token for row in TASK_EXPRESSIONS for token in row})
        self.register_buffer("task_tokens", torch.tensor(
            [[symbols.index(token) for token in row] for row in TASK_EXPRESSIONS]))
        self.register_buffer("pairs", torch.triu_indices(
            slots * anchors_per_slot, slots * anchors_per_slot, offset=1))
        self.width = width
        self.heads = heads
        self.words = nn.Embedding(len(symbols), width)
        self.elements = nn.Embedding(120, 6, padding_idx=0)
        self.names = nn.Embedding(252, 6, padding_idx=0)
        self.atom = _mlp(21, width, width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.edge = nn.Parameter(torch.tensor([[-1., .3], [-2., -.2], [-.5, .5], [.2, -.3]]))
        self.point = _mlp(2 * width, width, width)
        self.pool_keys = nn.Parameter(torch.randn(slots, anchors_per_slot, width) / math.sqrt(width))
        self.pool_prompt = nn.Linear(width, anchors_per_slot * width, bias=False)
        self.project = _mlp(len(self.pairs[0]) * 4 + slots * anchors_per_slot * 8 + width,
                            2 * width, dimension)
        self.pool_values = nn.Linear(width, 8)
        self.observable = _mlp(dimension + width, 2 * width, 2)

    def prompt(self, task):
        return self.words(self.task_tokens[task]).sum(1) / math.sqrt(3.)

    def read(self, z, task):
        prompt = self.prompt(task).unsqueeze(1).expand(-1, z.shape[1], -1)
        return self.observable(torch.cat((z, prompt), -1))

    def forward(self, xyz, reference, elem, names, resid, role, index, task, *, describe=False):
        b, t, slots, count, _ = xyz.shape
        valid = index >= 0
        xyz = xyz.masked_fill(~valid[:, None, :, :, None], 0.)
        reference = reference.masked_fill(~valid[..., None], 0.)
        ids = index.flatten(1)
        good = valid.flatten(1)
        same = good[:, :, None] & good[:, None] & (ids[:, :, None] == ids[:, None])
        pairs = good[:, :, None] & good[:, None] & ~same
        copies = same.sum(-1).clamp_min(1).float().log()
        atom = torch.cat((_atom_static(elem, resid, self.elements), self.names(names),
                          F.one_hot(role, 3).to(xyz.dtype)), -1)
        prompt = self.prompt(task)
        static = self.atom(atom.flatten(1, 2))
        qkv = self.qkv(static + prompt[:, None]).reshape(
            b, slots * count, 3, self.heads, self.width // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4)
        compatibility = (query @ key.transpose(-1, -2)) / math.sqrt(query.shape[-1])
        position = xyz.flatten(2, 3)
        native = torch.cdist(reference.flatten(1, 2), reference.flatten(1, 2),
                            compute_mode="donot_use_mm_for_euclid_dist").log1p()
        current = torch.cdist(position, position, compute_mode="donot_use_mm_for_euclid_dist").log1p()
        change = current - native[:, None]
        logits = (compatibility[:, None]
                  + current[:, :, None] * self.edge[0, :, None, None]
                  + native[:, None, None] * self.edge[1, :, None, None]
                  + change[:, :, None] * self.edge[2, :, None, None]
                  + change.abs()[:, :, None] * self.edge[3, :, None, None]
                  - copies[:, None, None, None])
        attend = logits.masked_fill(~pairs[:, None, None], torch.finfo(logits.dtype).min)
        attend = attend.softmax(-1) * pairs[:, None, None]
        message = (attend @ value[:, None]).transpose(2, 3).flatten(3)
        point = self.point(torch.cat((static[:, None].expand(-1, t, -1, -1), message), -1))
        point = point.reshape(b, t, slots, count, self.width)
        keys = self.pool_keys[None] + self.pool_prompt(prompt).reshape(b, 1, -1, self.width)
        pool_logits = torch.einsum("btskw,bsaw->btsak", point, keys)
        pool_mask = valid[:, None, :, None]
        weights = pool_logits.masked_fill(~pool_mask, torch.finfo(pool_logits.dtype).min)
        weights = weights.softmax(-1) * pool_mask
        centers = (weights @ xyz).flatten(2, 3)
        reference_centers = (weights @ reference[:, None]).flatten(2, 3)
        i, j = self.pairs
        current_lengths = (centers[:, :, i] - centers[:, :, j]).norm(dim=-1)
        reference_lengths = (reference_centers[:, :, i] - reference_centers[:, :, j]).norm(dim=-1)
        pair_valid = valid.any(-1).repeat_interleave(self.pool_keys.shape[1], dim=-1)
        edge_valid = (pair_valid[:, i] & pair_valid[:, j])[:, None, :]
        distances = torch.stack((current_lengths.log1p(), reference_lengths.log1p(),
                                 current_lengths - reference_lengths,
                                 torch.exp(-current_lengths / .8)), -1)
        edge_embedding = (distances * edge_valid[..., None]).flatten(2)
        pooled = (weights @ self.pool_values(point)).flatten(2)
        embedding = self.project(torch.cat((edge_embedding, pooled, prompt[:, None].expand(-1,t,-1)), -1))
        if describe:
            return embedding, weights, centers
        return embedding


def select_support(selector, xyz, elem, resid, role, task, reference, names, capacity):
    """Compute the nested support from past atom coordinates and the DSL query."""
    if hasattr(selector,"select_atoms"):
        return selector.select_atoms(xyz,elem,resid,role,task,reference,names,capacity)
    index, _ = selector._select(xyz, elem, resid, role, task, reference, names, 0.)
    if capacity == selector.k:
        return index
    scores = selector.router(xyz, elem, resid, role, selector.prompt(task), reference, names)
    return expand_slots(index, scores, capacity)


def standardized_state(observed, latent, mean, scale):
    """Lift measured coordinates and standardized learned variables into GLE state."""
    return torch.cat((observed, (latent - mean) / scale), -1)


class SparseAnchorForecaster(nn.Module):
    """Compose a fitted hard selector, geometry encoder, and free stochastic GLE."""

    def __init__(self, selector, geometry, dynamics, mean, scale, capacity):
        super().__init__()
        self.selector = selector
        self.geometry = geometry
        self.dynamics = dynamics
        self.register_buffer("latent_mean", mean)
        self.register_buffer("latent_scale", scale)
        self.capacity = capacity

    def project(self, xyz, elem, resid, role, task, reference, names, *, geometry_batch=None):
        if xyz.ndim != 4 or xyz.shape[1] != 3 or xyz.shape[-1] != 3:
            raise ValueError("Expected exactly three observed xyz frames")
        role = canonical_roles(role, task)
        index = select_support(self.selector, xyz, elem, resid, role, task, reference, names, self.capacity)
        safe = index.clamp_min(0)
        b = torch.arange(len(elem), device=elem.device)[:, None, None]
        exact = xyz.transpose(1, 2)[b, safe].permute(0, 3, 1, 2, 4)
        geometry_inputs = (exact,reference[b,safe],elem[b,safe],names[b,safe],
                           resid[b,safe],role[b,safe],index,task)
        width = len(xyz) if geometry_batch is None else geometry_batch
        states = []
        for offset in range(0,len(xyz),width):
            geometry = tuple(value[offset:offset+width] for value in geometry_inputs)
            z = self.geometry(*geometry)
            states.append(standardized_state(self.geometry.read(z,geometry[-1]),z[...,2:],
                                             self.latent_mean,self.latent_scale))
        return torch.cat(states),index

    def forward(self, xyz, elem, resid, role, task, temp, *, reference, names, origin,
                steps=16, draws=1, noise=None, regime=None, geometry_batch=None):
        history, support = self.project(xyz,elem,resid,role,task,reference,names,
                                        geometry_batch=geometry_batch)
        path = self.dynamics(history, task, temp, steps, draws, noise=noise, regime=regime, origin=origin)
        return history, support, path
