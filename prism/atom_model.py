"""Task-conditioned hard atom projection from three raw protein-atom frames.

Inputs use nanometres and kelvin. Atom and residue indices are zero based, and
-1 denotes padding. Roles 0, 1 and 2 mean background, operand A and operand B.
No task observable or future frame enters generation.
"""

import math

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn


# Composable DSL tokens in frozen task order. Region operands are supplied
# separately as atom masks and are never inferred from test trajectories.
TASK_EXPRESSIONS = (
    ("value", "global", "radius"),
    ("value", "global", "native_contact"),
    ("value", "blocks", "distance"),
    ("passage", "global", "instability"),
    ("value", "pair", "distance"),
    ("change", "pair", "contact"),
    ("loss", "region", "native_contact"),
    ("passage", "region", "instability"),
    ("order_a_first", "region", "instability"),
    ("recovery", "region", "instability"),
)


def _mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, outputs))


def _anchor_ids(valid, count=4):
    """Choose evenly spaced atom identities in the supplied support order."""
    n = valid.shape[-1]
    ranks = valid.sum(-1, keepdim=True).sub(1).clamp_min(0)
    ranks = ranks * torch.arange(count, device=valid.device) // (count - 1)
    atom_ids = torch.arange(n, device=valid.device).expand_as(valid)
    # Padding is permitted anywhere (short top-k slots and user-clamped maps).
    ordered = atom_ids.masked_fill(~valid, n).sort(-1).values
    return ordered.gather(-1, ranks)


def _distances(xyz, anchor_xyz, anchor_valid):
    """Generic invariant input to a learned point encoder, with no target CVs."""
    delta = xyz.unsqueeze(-2) - anchor_xyz.unsqueeze(-3)
    distances = torch.linalg.vector_norm(delta, dim=-1).log1p()
    return distances.masked_fill(~anchor_valid, 0)


def _atom_static(elem, resid, embedding):
    phase = resid.clamp_min(0).to(embedding.weight.dtype).unsqueeze(-1)
    phase = phase * phase.new_tensor([1.0, .1, .01])
    return torch.cat([embedding((elem + 1).clamp(0, 119)), phase.sin(), phase.cos()], -1)


class AtomRouter(nn.Module):
    """Two-pass global slot-to-atom attention, used exclusively to choose IDs."""

    def __init__(self, width, slots):
        super().__init__()
        self.element = nn.Embedding(120, 6, padding_idx=0)
        self.role = nn.Embedding(3, 4)
        self.keys = _mlp(6 + 6 + 4 + 3 * 4, width, width)
        self.query = nn.Linear(width, width)
        self.refine = nn.Linear(width, width)
        self.slots = nn.Parameter(torch.randn(slots, width) * .3)
        self.scale = 1 / math.sqrt(width)

    def forward(self, xyz, elem, resid, role, prompt):
        valid = elem >= 0
        anchor = _anchor_ids(valid)
        batch = torch.arange(len(elem), device=elem.device)[:, None]
        anchor_xyz = xyz.transpose(1, 2)[batch, anchor.clamp_max(elem.shape[1]-1)].transpose(1, 2)
        geom = _distances(xyz, anchor_xyz, (anchor < elem.shape[1])[:, None, None])
        geom = geom.transpose(1, 2).flatten(-2)
        atoms = self.keys(torch.cat([_atom_static(elem, resid, self.element),
                                     self.role(role.clamp(0, 2)), geom], -1))
        query = self.slots[None] + self.query(prompt)[:, None]
        keys = atoms.transpose(1, 2)
        preliminary = (query @ keys * self.scale).masked_fill(~valid[:, None], -torch.inf)
        context = preliminary.softmax(-1) @ atoms
        return ((query + self.refine(context)) @ keys * self.scale).masked_fill(
            ~valid[:, None], -torch.inf)


class AtomGeometry(nn.Module):
    """One point network shared by all slots and frames.

    The network is called *after* gathering. Its only geometric references
    are atoms in the supplied hard supports. Wide uses all atoms once with
    multiple learned pooling queries to keep memory linear in atom count.
    """

    def __init__(self, width, slots):
        super().__init__()
        self.element = nn.Embedding(120, 6, padding_idx=0)
        self.point = _mlp(6 + 6 + 3 + 4 + 2, width, width)
        self.pool_queries = nn.Parameter(torch.randn(slots, width) / math.sqrt(width))
        self.values = nn.Linear(width, 2)

    def forward(self, xyz, elem, resid, role, index, gate, *, wide):
        # [batch, slot, atom, time, xyz], exact advanced-index gather.
        batch = torch.arange(len(elem), device=elem.device)[:, None, None]
        selected = index.clamp_min(0)
        valid = index >= 0
        coords = xyz.transpose(1, 2)[batch, selected].transpose(2, 3)
        # Each slot's four local references and two shared cross-slot references.
        anchors = _anchor_ids(valid)
        n = selected.shape[-1]
        refs = coords.gather(3, anchors.clamp_max(n-1)[:, :, None, :, None].expand(
            -1, -1, xyz.shape[1], -1, 3))
        local = _distances(coords, refs, (anchors < n)[:, :, None, None])
        shared_valid = valid.flatten(1)
        shared_ids = _anchor_ids(shared_valid, count=2)
        flat = coords.transpose(1, 2).flatten(2, 3)
        shared_refs = flat.gather(2, shared_ids.clamp_max(flat.shape[2]-1)[:, None, :, None].expand(
            -1, xyz.shape[1], -1, 3))
        shared = _distances(coords, shared_refs[:, None],
                            (shared_ids < flat.shape[2])[:, None, None, None])
        features = _atom_static(elem[batch, selected], resid[batch, selected], self.element)
        roles = nn.functional.one_hot(role[batch, selected].clamp(0, 2), 3).to(xyz.dtype)
        features = torch.cat([features, roles], -1)[:, :, None].expand(-1, -1, xyz.shape[1], -1, -1)
        atoms = self.point(torch.cat([features, local, shared], -1))
        values = self.values(atoms)
        if wide:
            logits = torch.einsum("btkh,sh->bstk", atoms[:, 0], self.pool_queries)
            values = values.expand(-1, self.pool_queries.shape[0], -1, -1, -1)
        else:
            logits = torch.einsum("bstkh,sh->bstk", atoms, self.pool_queries)
        # An ablated empty slot has exactly zero code.
        logits = logits.masked_fill(~valid[:, :, None], torch.finfo(logits.dtype).min)
        weights = logits.softmax(-1) * valid[:, :, None]
        if gate is not None:
            weights = weights * gate[:, :, None]
        return (weights[..., None] * values).sum(-2).transpose(1, 2).flatten(2)


class LatentGLE(nn.Module):
    """Stable discrete harmonic GLE with one damped auxiliary per coordinate.

    Orthogonal position/velocity and velocity/memory rotations follow diagonal
    damping. The deterministic transition is contractive in Euclidean norm.
    The causal impulse response evaluates the same linear stochastic recursion
    in batch. Only the initial q history, static temperature and noise enter.
    """

    def __init__(self, coordinates, memory):
        super().__init__()
        self.memory = memory
        self.frequency = nn.Parameter(torch.full((coordinates,), -1.8))
        self.friction = nn.Parameter(torch.zeros(coordinates))
        self.equilibrium = nn.Parameter(torch.zeros(coordinates))
        self.bath_scale = nn.Parameter(torch.full((coordinates,), -1.))
        if memory:
            self.coupling = nn.Parameter(torch.full((coordinates,), -.8))
            self.memory_decay = nn.Parameter(torch.full((coordinates,), .6))

    def transition(self):
        theta = .01 + .35 * self.frequency.sigmoid()
        c, s = theta.cos(), theta.sin()
        decay = .5 + .495 * self.friction.sigmoid()
        if self.memory:
            angle = .4 * self.coupling.tanh()
            a, b = angle.cos(), angle.sin()
            md = .55 + .445 * self.memory_decay.sigmoid()
            rows = [torch.stack([.999*c, s*a*decay, s*b*md], -1),
                    torch.stack([-.999*s, c*a*decay, c*b*md], -1),
                    torch.stack([torch.zeros_like(c), -b*decay, a*md], -1)]
            baths = torch.stack([decay, md], -1)
        else:
            rows = [torch.stack([.999*c, s*decay], -1), torch.stack([-.999*s, c*decay], -1)]
            baths = decay[:, None]
        return torch.stack(rows, -2), baths

    def forward(self, history, temp, horizon, draws):
        q = history[:, -1] - self.equilibrium
        v = history[:, -1] - history[:, -2]
        state = [q, v]
        if self.memory:
            state.append(history[:, -2] - history[:, -3])
        initial = torch.stack(state, -1)
        transition, baths = self.transition()
        powers = transition[None]
        while len(powers) < horizon:
            extension = powers[-1:] @ powers[:horizon - len(powers)]
            powers = torch.cat([powers, extension], 0)
        responses = powers[:, :, 0]
        mean = torch.einsum("tcj,bcj->btc", responses, initial) + self.equilibrium
        # Bath noise enters damped v (and m), before the two rotations.
        noise_scale = (1 - baths.square()).sqrt() / baths
        kernel = responses[:, :, 1:] * noise_scale * (.005 + .12*self.bath_scale.sigmoid())[:, None]
        noise = torch.randn((len(q), draws, horizon, *baths.shape), device=q.device, dtype=q.dtype)
        # Causal zero-padded convolution over t, independently per coordinate/bath.
        if horizon <= 48:
            ticks = torch.arange(horizon, device=q.device)
            lag = ticks[:, None] - ticks[None, :]
            impulse = kernel[lag.clamp_min(0)] * (lag >= 0)[:, :, None, None]
            sample = torch.einsum("bdicj,ticj->bdtc", noise, impulse)
        else:
            nfft = 1 << (2*horizon - 1).bit_length()
            transformed = torch.fft.rfft(noise.float(), n=nfft, dim=2)
            impulse = torch.fft.rfft(kernel.float(), n=nfft, dim=0)
            sample = torch.fft.irfft((transformed * impulse).sum(-1), n=nfft, dim=2)[:, :, :horizon]
            sample = sample.to(q.dtype)
        thermal = (temp.to(q.dtype).clamp_min(1.) / 300.).sqrt()
        return mean[:, None] + sample * thermal[:, None, None, None]


class AtomModel(nn.Module):
    def __init__(self, mode="aligned", n_tasks=10, *, slots=4, k=8, width=32):
        super().__init__()
        if mode not in {"aligned", "universal", "markov", "wide"}:
            raise ValueError(f"unknown atom model mode {mode}")
        if not 1 <= n_tasks <= len(TASK_EXPRESSIONS) or min(slots, k, width) < 1:
            raise ValueError("invalid task or model dimensions")
        self.mode, self.slots, self.k = mode, slots, k
        vocab = sorted(set(word for expression in TASK_EXPRESSIONS for word in expression))
        tokens = [[vocab.index(word) for word in expression] for expression in TASK_EXPRESSIONS[:n_tasks]]
        self.register_buffer("tokens", torch.tensor(tokens))
        self.words = nn.Embedding(len(vocab), width)
        self.router = AtomRouter(width, slots) if mode != "wide" else None
        self.encoder = AtomGeometry(width, slots)
        self.dynamics = LatentGLE(2 * slots, memory=mode != "markov")
        self.readout = _mlp(6 * slots + width + 1, width, n_tasks)

    def _prompt(self, task):
        return self.words(self.tokens[task]).sum(-2) / math.sqrt(3)

    def _select(self, xyz, elem, resid, role, task, exploration):
        prompt = self._prompt(task)
        if self.mode == "universal":
            prompt = torch.zeros_like(prompt)
            role = torch.zeros_like(role)
        scores = self.router(xyz, elem, resid, role, prompt)
        ranked = scores
        if self.training and exploration:
            u = torch.rand_like(scores).clamp(1e-6, 1.-1e-6)
            ranked = scores - exploration * (-u.log()).log()
        index = ranked.topk(min(self.k, scores.shape[-1]), -1).indices
        chosen = scores.gather(-1, index).isfinite()
        # Remove score ordering as a potential continuous-router side channel.
        index = index.masked_fill(~chosen, scores.shape[-1]).sort(-1).values
        index = index.masked_fill(index == scores.shape[-1], -1)
        index = nn.functional.pad(index, (0, self.k - index.shape[-1]), value=-1)
        gate = None
        if self.training:
            # Unit forward gate applied only to gathered values. Centered scores
            # supply a low-variance straight-through surrogate for hard top-k.
            log_probs = scores.log_softmax(-1).gather(-1, index.clamp_min(0))
            log_probs = log_probs.masked_fill(index < 0, 0)
            gate = 1 + (log_probs - log_probs.detach())
        return index, gate

    @staticmethod
    def _replace_distal(xyz, elem, role, index):
        """Replace one distal background atom per slot by an element-matched control.

        The candidate farthest from either operand at the final observed frame is
        replaced with the nearest spatial neighbour of the same element and role
        outside the union of selected atoms. Distal means >=0.8 nm from both
        operands. Leave slots with no valid match intact.
        """
        # Routing IDs are discrete. Compute nearest-neighbour lookup on the host
        # in one transfer per array, avoiding a device barrier for each slot.
        ids = index.detach().cpu().numpy()
        result = ids.copy()
        points = xyz[:, -1].detach().cpu().numpy()
        elements = elem.detach().cpu().numpy()
        roles = role.detach().cpu().numpy()
        for b, slots in enumerate(ids):
            valid = elements[b] >= 0
            operand = valid & (roles[b] > 0)
            chosen = slots[slots >= 0]
            if not operand.any() or not (roles[b, chosen] == 0).any():
                continue
            distances = cKDTree(points[b, operand]).query(points[b])[0]
            available = valid & (roles[b] == 0) & (distances >= .8)
            available[chosen] = False
            for k, members in enumerate(slots):
                eligible = (members >= 0) & (roles[b,members] == 0) & (distances[members] >= .8)
                if not eligible.any():
                    continue
                pos = np.argmax(np.where(eligible, distances[members], -np.inf))
                old = members[pos]
                pool = np.flatnonzero(available & (elements[b] == elements[b,old]))
                if len(pool):
                    displacement = points[b,pool] - points[b,old]
                    new = pool[np.square(displacement).sum(-1).argmin()]
                    result[b,k,pos] = new
                    available[new] = False
        result[result < 0] = elem.shape[-1]
        result.sort(axis=-1)
        result[result == elem.shape[-1]] = -1
        return torch.as_tensor(result, device=index.device)

    def decode(self, generated, task, temp):
        """Only future generated coordinates and static task/temperature inputs."""
        length = generated.shape[2]
        cut = max(1, length // 2)
        path = torch.cat([generated[:, :, -1], generated[:, :, :cut].mean(2),
                          generated[:, :, length//2:].mean(2)], -1)
        static = torch.cat([self._prompt(task), (temp[:, None].to(path.dtype) - 400.) / 100.], -1)
        output = self.readout(torch.cat([path, static[:, None].expand(-1, path.shape[1], -1)], -1))
        return output.gather(-1, task[:, None, None].expand(-1, path.shape[1], 1)).squeeze(-1)

    def forward(self, xyz, elem, resid, role, task, temp, *, horizon=16, draws=1,
                exploration=0., route_task=None, route_role=None, intervention=None):
        if xyz.ndim != 4 or xyz.shape[1] != 3 or xyz.shape[-1] != 3:
            raise ValueError("expected exactly three raw xyz frames [B,3,N,3]")
        if min(horizon, draws) < 1:
            raise ValueError("horizon and draws must be positive")
        gate = None
        wide = self.mode == "wide"
        if isinstance(intervention, torch.Tensor):
            index = intervention
            if wide or index.shape != (len(elem), self.slots, self.k):
                raise ValueError("fixed support must match sparse slot and atom dimensions")
            if ((index < -1) | (index >= elem.shape[1])).any():
                raise ValueError("fixed support index outside topology")
            batch = torch.arange(len(elem), device=elem.device)[:, None, None]
            if ((elem[batch, index.clamp_min(0)] < 0) & (index >= 0)).any():
                raise ValueError("fixed support includes a padded atom")
        elif wide:
            if intervention is not None:
                raise ValueError("wide baseline has no sparse support to intervene on")
            index = torch.arange(elem.shape[1], device=elem.device).expand_as(elem)
            index = index.masked_fill(elem < 0, -1)[:, None]
        else:
            index, gate = self._select(xyz, elem, resid, role if route_role is None else route_role,
                                       task if route_task is None else route_task, exploration)
            if intervention == "remove_distal":
                index = self._replace_distal(xyz, elem, role, index)
                gate = None
            elif intervention is not None:
                if intervention == "remove_slot" or intervention.startswith("remove_slot:"):
                    slot = 0 if intervention == "remove_slot" else int(intervention.split(":")[1])
                    if not 0 <= slot < self.slots:
                        raise ValueError("slot index outside model")
                    index = index.clone()
                    index[:, slot] = -1
                else:
                    raise ValueError(f"unknown intervention {intervention}")
        # Universal has a shared task-independent representation. In sparse
        # conditioned arms even the true operand mask is withheld from the
        # encoder, so swaps change only the integer atom selection. Wide has
        # no sparse selector and receives the true static operand labels.
        encode_role = role if wide else torch.zeros_like(role)
        history = self.encoder(xyz, elem, resid, encode_role, index, gate, wide=wide)
        generated = self.dynamics(history, temp, horizon, draws)
        return self.decode(generated, task, temp), index, history[:, -1]
