"""Hard task-conditioned atom supports, invariant geometry, and discrete stochastic GLE."""

import math

import torch
from torch import nn
import torch.nn.functional as F

from prism.atom_model import TASK_EXPRESSIONS, _atom_static, _mlp
from prism.atom_rich import ReferenceRouter


def canonical_roles(role, task):
    """Canonicalize equivalent operands while preserving directed task semantics."""
    n = role.shape[-1]
    ids = torch.arange(n, device=role.device).expand_as(role)
    first = ids.masked_fill(role != 1, n).amin(-1)
    second = ids.masked_fill(role != 2, n).amin(-1)
    swap = ((task == 4) | (task == 5)) & (first > second)
    return torch.where(swap[:, None] & (role > 0), 3 - role, role)


def _choose(scores, k, exploration):
    ranked = scores
    if exploration:
        uniform = torch.rand_like(scores).clamp(1e-6, 1. - 1e-6)
        ranked = scores - exploration * (-uniform.log()).log()
    values, ids = ranked.topk(min(k, scores.shape[-1]), dim=-1)
    return F.pad(ids.masked_fill(~values.isfinite(), -1), (0, max(0, k - scores.shape[-1])), value=-1)


def fixed_role_support(role, elem, names, ca_key, k):
    """Development control with static task operand coverage and no temporal geometry."""
    b, n = elem.shape
    order = torch.arange(n, device=elem.device).expand_as(elem)
    residue_atoms = names == ca_key
    valid = elem >= 0
    phase = torch.arange(4, device=elem.device).view(1, 4, 1)
    # Four evenly spaced sequence regions provide generic background coverage.
    fraction = order[:, None] / valid.sum(-1).clamp_min(1)[:, None, None]
    key = (fraction - (phase + .5) / 4.).abs()
    scores = (role[:, None] > 0).float() * 2.0 + residue_atoms[:, None] * 1.0 - key
    scores = scores.masked_fill(~valid[:, None], -torch.inf)
    return _choose(scores, k, 0.)


class RelationalProjection(nn.Module):
    """Score two rounds of atoms and encode pair relations within the hard union."""

    def __init__(self, coordinates=32, k=16, width=32):
        super().__init__()
        if coordinates < 4 or coordinates % 4 or k < 2:
            raise ValueError("Expected four slots and at least two atom positions per slot")
        self.k = k
        symbols = {t for row in TASK_EXPRESSIONS for t in row}
        vocab = {key: i for i, key in enumerate(sorted(symbols))}
        self.register_buffer("tokens", torch.tensor([[vocab[t] for t in row] for row in TASK_EXPRESSIONS]))
        self.words = nn.Embedding(len(vocab), width)
        self.router = ReferenceRouter(width, 4)
        self.set_scores = _mlp(9, width, 1)
        self.elements = nn.Embedding(120, 6, padding_idx=0)
        self.names = nn.Embedding(252, 6, padding_idx=0)
        self.atom = _mlp(21, width, width // 2)
        self.relation = _mlp(width + 5, width, width)
        self.point = _mlp(width + width // 2, width, width)
        self.pool_keys = nn.Parameter(torch.randn(4, width) / math.sqrt(width))
        self.values = nn.Linear(width, coordinates // 4)

    def prompt(self, task):
        return self.words(self.tokens[task]).sum(1) / math.sqrt(3.)

    def _select(self, xyz, elem, resid, role, task, reference, names, exploration):
        scores = self.router(xyz, elem, resid, role, self.prompt(task), reference, names)
        first = _choose(scores, self.k // 2, exploration)
        valid = first >= 0
        i = first.clamp_min(0)
        batch = torch.arange(len(elem), device=elem.device)[:, None, None]
        xyz_now = xyz[:, -1]
        distances = (xyz_now[:, None, :, None] - xyz_now[batch, i][:, :, None]).norm(dim=-1)
        roles = F.one_hot(role, 3).to(xyz.dtype)
        selected = roles[batch, i] * valid[..., None]
        density = torch.einsum("bsnk,bskc->bsnc", torch.exp(-distances), selected)
        histogram = selected.sum(-2)[:, :, None].expand_as(density)
        features = torch.cat((roles[:, None].expand_as(density), density, histogram), -1)
        refinement = self.set_scores(features).squeeze(-1)
        used = torch.zeros_like(scores).scatter_add_(-1, i, valid.to(scores.dtype)) > 0
        remaining = (scores + refinement).masked_fill(used, -torch.inf)
        second = _choose(remaining, self.k - first.shape[-1], exploration)
        index = torch.cat((first, second), -1)
        gate = None
        if self.training:
            centers = scores.log_softmax(-1).gather(-1, first.clamp_min(0))
            # Fully occupied slots have no available atoms for a second round.
            empty = ~remaining.isfinite().any(-1, keepdim=True)
            safe = torch.where(empty, torch.zeros_like(remaining), remaining)
            next_centers = safe.log_softmax(-1).gather(-1, second.clamp_min(0))
            values = torch.cat((centers, next_centers), -1).masked_fill(index < 0, 0.)
            gate = 1. + (values - values.detach())
        return index, gate

    def encode(self, xyz, elem, resid, role, reference, names, index, gate=None):
        """Each ordered edge uses exact selected atom geometry in both structures."""
        b, slots, k = index.shape
        batch = torch.arange(b, device=elem.device)[:, None]
        i = index.flatten(1).clamp_min(0)
        valid = index.flatten(1) >= 0
        r = resid[batch, i]
        local_role = F.one_hot(role[batch, i], 3).to(xyz.dtype)
        atom = self.atom(torch.cat((_atom_static(elem[batch, i], r, self.elements),
                                    self.names(names[batch, i]), local_role), -1))
        length = i.shape[-1]
        both = valid[:, :, None] & valid[:, None, :] & (i[:, :, None] != i[:, None, :])
        residue_sep = (r[:, :, None] - r[:, None, :]).abs().to(xyz.dtype).log1p() / 5.
        static_ref = reference[batch, i]
        native = torch.cdist(static_ref, static_ref).log1p()
        xyz_selected = xyz.transpose(1, 2)[batch, i].transpose(1, 2)
        now = torch.cdist(xyz_selected, xyz_selected).log1p()
        t = now.shape[1]
        left = atom[:, :, None].expand(-1, -1, length, -1)
        right = atom[:, None].expand(-1, length, -1, -1)
        pair_static = torch.cat((left, right, native[..., None], residue_sep[..., None]), -1)
        natives = native[:, None].expand(-1, t, -1, -1)
        actual = torch.stack((now, now - natives, (now - natives).abs()), -1)
        pair = self.relation(torch.cat((pair_static[:, None].expand(-1,t,-1,-1,-1), actual), -1))
        edge_weight = both[:, None, :, :, None].to(xyz.dtype)
        if gate is not None:
            edge_weight = edge_weight * gate.flatten(1)[:, None, None, :, None]
        pooled = (pair * edge_weight).sum(-2) / both.sum(-1).clamp_min(1)[:, None, :, None]
        point = self.point(torch.cat((atom[:, None].expand(-1,t,-1,-1), pooled), -1))
        point = point.reshape(b, t, slots, k, -1)
        logits = torch.einsum("btskh,sh->btsk", point, self.pool_keys)
        valid_slots = index[:, None] >= 0
        weights = logits.masked_fill(~valid_slots, torch.finfo(logits.dtype).min).softmax(-1) * valid_slots
        if gate is not None:
            weights = weights * gate[:, None]
        return (self.values(point) * weights[..., None]).sum(-2).flatten(2)

    def forward(self, xyz, elem, resid, role, task, temp, *, reference, names, fixed=None, exploration=0.):
        if xyz.ndim != 4 or xyz.shape[1] != 3 or xyz.shape[-1] != 3:
            raise ValueError("Expected exactly three observed xyz frames")
        role = canonical_roles(role, task)
        if fixed is None:
            index, gate = self._select(xyz, elem, resid, role, task, reference, names,
                                       exploration if self.training else 0.)
        else:
            index, gate = fixed, None
        return self.encode(xyz, elem, resid, role, reference, names, index, gate), index


class CoupledGLE(nn.Module):
    """Mode-dependent stable velocity/bath dynamics in a learned orthogonal basis."""

    def __init__(self, dimension, mode="coupled"):
        super().__init__()
        if mode not in ("coupled", "diagonal", "markov"):
            raise ValueError(f"Unknown mode {mode}")
        self.mode = mode
        self.register_buffer("identity", torch.eye(dimension))
        if mode != "diagonal":
            self.rotation = nn.Parameter(torch.randn(dimension, dimension) * .02)
        self.offset = nn.Embedding(len(TASK_EXPRESSIONS), dimension)
        nn.init.zeros_(self.offset.weight)
        self.temperature = nn.Parameter(torch.zeros(dimension))
        self.frequency = nn.Parameter(torch.full((dimension,), -2.5))
        self.velocity_decay = nn.Parameter(torch.ones(dimension) * .2)
        self.memory_decay = nn.Parameter(torch.ones(dimension) * 1.)
        self.memory_coupling = nn.Parameter(torch.full((dimension,), -.8))
        self.bath = nn.Parameter(torch.full((dimension,), -2.))
        self.velocity_init = nn.Parameter(torch.full((dimension,), .2))
        self.memory_init = nn.Parameter(torch.full((dimension,), .2))

    def basis(self):
        if self.mode == "diagonal":
            return self.identity
        skew = (self.rotation - self.rotation.T) * .25
        return torch.linalg.solve(self.identity + skew, self.identity - skew)

    def forward(self, history, task, temp, steps, draws, *, noise=None, zero_aux=False):
        if history.ndim != 3 or history.shape[1] != 3 or history.shape[-1] != len(self.identity):
            raise ValueError("Expected exactly three projected history frames")
        if steps < 1 or draws < 1:
            raise ValueError("Rollout requires at least one step and draw")
        if noise is not None and noise.shape != (len(history), draws, steps, history.shape[-1], 2):
            raise ValueError("Noise must cover each batch, draw, step and bath")
        basis = self.basis()
        original = history @ basis
        equilibrium = self.offset(task) + ((temp[:, None] - 400.) / 100.) * self.temperature
        q = original[:, None, -1] - equilibrium[:, None]
        v = (original[:, None, -1] - original[:, None, -2]) * self.velocity_init
        auxiliary = (original[:, None, -2] - original[:, None, -3]) * self.memory_init
        if zero_aux:
            auxiliary = torch.zeros_like(auxiliary)
        theta = .001 + .30 * self.frequency.sigmoid()
        cos, sin = theta.cos(), theta.sin()
        alpha = .6 + .395 * self.velocity_decay.sigmoid()
        beta = .6 + .395 * self.memory_decay.sigmoid()
        strength = .5 * self.memory_coupling.tanh()
        if self.mode == "markov":
            strength = torch.zeros_like(strength)
        c, s = strength.cos(), strength.sin()
        if noise is None:
            noise = torch.randn((len(history), draws, steps, history.shape[-1], 2),
                                device=history.device, dtype=history.dtype)
        sigma = (.002 + .3 * self.bath.sigmoid()) * (temp[:, None] / 400.).sqrt()
        positions = []
        for step in range(steps):
            v = alpha * v + sigma[:, None] * noise[:, :, step, :, 0]
            auxiliary = beta * auxiliary + sigma[:, None] * noise[:, :, step, :, 1]
            v, auxiliary = c * v + s * auxiliary, -s * v + c * auxiliary
            q, v = .9999 * cos * q + sin * v, -.9999 * sin * q + cos * v
            positions.append(q + equilibrium[:, None])
        return torch.stack(positions, dim=2) @ basis.T
