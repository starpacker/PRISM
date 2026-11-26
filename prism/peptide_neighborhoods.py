"""Learn to acquire overlapping peptide neighborhoods from exact legal coordinates."""

import torch
from torch import nn
import torch.nn.functional as F

from prism.atom_model import TASK_EXPRESSIONS, _mlp
from prism.sparse_anchors import select_support


# The static metadata uses hashed PDB names. Element checks disambiguate codes across elements.
BACKBONE = ((131, 3), (7, 2), (67, 2), (31, 4))
STRUCTURE_TASKS = tuple(i for i, expr in enumerate(TASK_EXPRESSIONS) if expr[2] == "instability")


def peptide_motifs(ref, elem, names, resid):
    """Find N–CA–C–O quartets and the adjacent bonded C and N atoms."""
    n = elem.shape[1]
    residues = int(resid.masked_fill(elem < 0, -1).max()) + 1
    atoms = torch.arange(n, device=elem.device).expand_as(elem)
    slots = []
    for atom_name, element in BACKBONE:
        valid = (names == atom_name) & (elem == element) & (resid >= 0)
        slot = elem.new_full((len(elem), residues + 1), n)
        slot.scatter_reduce_(1, resid.masked_fill(~valid, residues), atoms.masked_fill(~valid, n),
                             reduce="amin", include_self=True)
        slots.append(slot[:, :max(1, residues)])
    quartet = torch.stack(slots, dim=-1)
    nitrogen, _, carbon, _ = quartet.unbind(-1)
    batch = torch.arange(len(elem), device=elem.device)[:, None]
    c = carbon[:, :-1]
    following = nitrogen[:, 1:]
    distance = (ref[batch, c.clamp_max(n-1)] - ref[batch, following.clamp_max(n-1)]).norm(dim=-1)
    linked = (c < n) & (following < n) & (distance > .08) & (distance < .22)
    previous = F.pad(c.masked_fill(~linked, n), (1, 0), value=n)
    following = F.pad(following.masked_fill(~linked, n), (0, 1), value=n)
    group = torch.cat((previous[..., None], quartet, following[..., None]), dim=-1)
    return group.masked_fill((group >= n) | (quartet >= n).any(-1, keepdim=True), -1)


def peptide_angles(xyz, motifs):
    """Paired sine/cosine features for observed phi and psi, with an explicit mask."""
    phi = motifs[..., :4]
    psi = motifs[..., (1, 2, 3, 5)]
    ids = torch.stack((phi, psi), dim=-2)
    known = (ids >= 0).all(-1)
    batch = torch.arange(len(xyz), device=xyz.device)[:, None, None, None]
    points = xyz.transpose(1, 2)[batch, ids.clamp_min(0)].permute(0, 4, 1, 2, 3, 5)
    a, b, c = points.diff(dim=-2).unbind(-2)
    left = F.normalize(torch.linalg.cross(a, b), dim=-1, eps=1e-8)
    right = F.normalize(torch.linalg.cross(b, c), dim=-1, eps=1e-8)
    sine = (torch.linalg.cross(left, right) * F.normalize(b, dim=-1, eps=1e-8)).sum(-1)
    cosine = (left * right).sum(-1)
    values = torch.stack((sine, cosine), dim=-1)
    return values.masked_fill(~known[:, None, :, :, None], 0.).flatten(-2), known


def pack_neighborhoods(base, motifs, score, active, per_slot):
    """Keep complete neighborhoods together, then fill remaining per-slot budget with singles."""
    rows, slots, capacity = base.shape
    if per_slot < 1 or per_slot * motifs.shape[-1] > capacity:
        raise ValueError("Peptide neighborhoods must fit the hard per-slot budget")
    count = slots * per_slot
    value, choice = score.topk(min(count, score.shape[-1]))
    gathered = motifs.gather(1, choice[..., None].expand(-1, -1, motifs.shape[-1]))
    gathered = gathered.masked_fill(~value.isfinite()[..., None], -1)
    gathered = F.pad(gathered, (0, 0, 0, count - gathered.shape[1]), value=-1)
    sequence = gathered.reshape(rows, per_slot, slots, -1).transpose(1, 2).flatten(2)
    proposed = torch.cat((sequence, base), dim=-1)
    duplicate = (proposed.unsqueeze(-1) == proposed.unsqueeze(-2)).tril(-1).any(-1)
    eligible = (proposed >= 0) & ~duplicate
    rank = -torch.arange(proposed.shape[-1], device=base.device, dtype=score.dtype)
    value, choice = rank.expand_as(proposed).masked_fill(~eligible, -torch.inf).topk(capacity)
    selected = proposed.gather(-1, choice).masked_fill(~value.isfinite(), -1)
    return torch.where(active[:, None, None], selected, base)


def role_for(motifs, role):
    return role.gather(1, motifs[..., 2].clamp_min(0)).masked_fill(motifs[..., 2] < 0, 0)


class PeptideSelector(nn.Module):
    """Learn a shared neighborhood ranking and a DSL-conditioned acquisition gate."""

    def __init__(self, base, width, per_slot, use_groups):
        super().__init__()
        self.base = base
        self.per_slot = per_slot
        self.use_groups = use_groups
        self.gate = _mlp(width, width, 1)
        self.rank = _mlp(width + 38, width, 1)

    def activity(self, task):
        return self.gate(self.base.base.prompt(task)).squeeze(-1)

    def forward(self, xyz, ref, elem, resid, role, task, names):
        motifs = peptide_motifs(ref, elem, names, resid)
        angle, known = peptide_angles(xyz, motifs)
        static, _ = peptide_angles(ref[:, None], motifs)
        center = motifs[..., 2].clamp_min(0)
        batch = torch.arange(len(elem), device=elem.device)[:, None]
        region = role_for(motifs, role)
        distance = torch.cdist(ref[batch, center], ref[batch, center])
        in_query = (region > 0) & (motifs[..., 2] >= 0)
        near = (-distance.masked_fill(~in_query[:, None, :], torch.inf).amin(-1) / .8).exp()
        prompt = self.base.base.prompt(task)[:, None].expand(-1, motifs.shape[1], -1)
        flatten = lambda x: x.transpose(1, 2).flatten(2)
        features = torch.cat((prompt, flatten(angle), flatten(angle - static),
                              flatten(angle.diff(dim=1)), known.to(xyz.dtype),
                              F.one_hot(region, 3).to(xyz.dtype), near[..., None]), dim=-1)
        return motifs, angle, known, region, near, self.rank(features).squeeze(-1)

    def select_atoms(self, xyz, elem, resid, role, task, reference, names, capacity):
        result = select_support(self.base, xyz, elem, resid, role, task, reference, names, capacity)
        if not self.use_groups:
            return result
        active = self.activity(task) > 0.
        if not active.any():
            return result
        motifs, *_, score = self(xyz[active], reference[active], elem[active], resid[active],
                                  role[active], task[active], names[active])
        result[active] = pack_neighborhoods(result[active], motifs,
            score.masked_fill(motifs[..., 2] < 0, -torch.inf), active[active], self.per_slot)
        return result


class SelectedPeptideGeometry(nn.Module):
    """Learn an orientation correction on acquired atoms, starting at the previous map."""

    def __init__(self, base, active, channels):
        super().__init__()
        self.base = base
        self.width = base.width
        self.channels = channels
        self.register_buffer("active", active.bool())
        self.token = _mlp(self.width + 13, self.width, self.channels)
        self.attention = nn.Linear(self.channels, 1)
        self.residual = _mlp(self.width + 3 * (self.channels + 1), self.width, 2 + self.channels)
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    @property
    def observable(self):
        return self.base.observable

    def read(self, z, task):
        return torch.where(self.active[task, None, None], z[..., :2], self.base.read(z, task))

    def forward(self, xyz, ref, elem, names, resid, role, index, task, *, describe=False):
        result = self.base(xyz, ref, elem, names, resid, role, index, task, describe=describe)
        z = result[0] if describe else result
        active = self.active[task]
        if not active.any():
            return result
        xyz = xyz[active].flatten(2, 3)
        ref, elem, names, resid, role, index = (x[active].flatten(1, 2) for x in
                                               (ref, elem, names, resid, role, index))
        motifs = peptide_motifs(ref, elem.masked_fill(index < 0, -1), names, resid)
        angle, known = peptide_angles(xyz, motifs)
        static, _ = peptide_angles(ref[:, None], motifs)
        region = role_for(motifs, role)
        roles = F.one_hot(region, 3)
        prompt = self.base.anchor.prompt(task[active])
        temp = angle.shape[1]
        token = self.token(torch.cat((angle, angle - static,
            known[:, None].expand(-1, temp, -1, -1).to(angle.dtype),
            roles[:, None].expand(-1, temp, -1, -1).to(angle.dtype),
            prompt[:, None, None].expand(-1, temp, motifs.shape[1], -1)), dim=-1))
        mask = (known.any(-1)[..., None] & roles.bool()).transpose(1, 2)
        weight = self.attention(token).squeeze(-1)[:, :, None]
        weight = weight.masked_fill(~mask[:, None], torch.finfo(weight.dtype).min).softmax(-1)
        pooled = (weight * mask[:, None]) @ token
        count = mask.sum(-1).log1p()[:, None, :, None].expand(-1, temp, -1, -1)
        change = self.residual(torch.cat((torch.cat((pooled, count), dim=-1).flatten(2),
                                        prompt[:, None].expand(-1, temp, -1)), dim=-1))
        change = change * mask.any((1, 2))[:, None, None]
        variables = z[active]
        observed = self.base.read(variables, task[active])
        hybrid = z.clone()
        hybrid[active] = torch.cat((observed + change[..., :2], variables[..., 2:-self.channels],
                                     variables[..., -self.channels:] + change[..., 2:]), dim=-1)
        return (hybrid, *result[1:]) if describe else hybrid
