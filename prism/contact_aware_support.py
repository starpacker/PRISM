"""Task-conditioned hard atom support with jointly proposed structural relations."""

from dataclasses import dataclass
import hashlib

import torch
from torch import nn
import torch.nn.functional as F

from prism.atom_model import TASK_EXPRESSIONS, _mlp


CA_NAME = int.from_bytes(hashlib.blake2b(b"CA",digest_size=2).digest(),"little") % 251 + 1
CONTACT_TASKS = tuple(i for i,expr in enumerate(TASK_EXPRESSIONS) if "native_contact" in expr)
GLOBAL_TASKS = tuple(i for i,expr in enumerate(TASK_EXPRESSIONS) if "global" in expr)


@dataclass
class Contacts:
    atoms: torch.Tensor
    features: torch.Tensor
    native: torch.Tensor
    roles: torch.Tensor
    valid: torch.Tensor


def contact_proposals(xyz, elem, resid, role, reference, names):
    """Enumerate a sparse set of near-native residue relations from the legal past."""
    if xyz.shape[1] != 3:
        raise ValueError("Expected three observed frames")
    available = (names == CA_NAME) & (elem >= 0)
    count = max(2,int(available.sum(-1).max()))
    source = torch.arange(elem.shape[1],device=elem.device).expand_as(elem)
    ids = source.masked_fill(~available,elem.shape[1]).sort().values[:, :count]
    ids = F.pad(ids,(0,count-ids.shape[1]),value=elem.shape[1])
    a,b = torch.triu_indices(count,count,offset=1,device=elem.device)
    pair = torch.stack((ids[:,a],ids[:,b]),-1)
    present = (pair < elem.shape[1]).all(-1)
    batch = torch.arange(len(elem),device=elem.device)[:,None,None]
    pair = pair.clamp_max(elem.shape[1]-1)
    native_pair = reference[batch,pair]
    native = (native_pair[:,:,0]-native_pair[:,:,1]).norm(dim=-1)
    sep = (resid[batch,pair].diff(dim=-1).squeeze(-1)).abs()
    near = present & (sep >= 4) & (native < 1.2)
    limit = max(1,int(near.sum(-1).max()))
    rank = -torch.arange(pair.shape[1],device=elem.device,dtype=xyz.dtype).expand_as(native)
    ordering = rank.masked_fill(~near,-torch.inf).topk(limit).indices
    pair = pair.gather(1,ordering[...,None].expand(-1,-1,2))
    native = native.gather(1,ordering)
    sep = sep.gather(1,ordering)
    valid = near.gather(1,ordering)
    roles = role[batch,pair]
    exact = xyz.transpose(1,2)[batch,pair]
    d = (exact[:,:,0]-exact[:,:,1]).norm(dim=-1)
    features = torch.cat((native[...,None],d,d-native[...,None],d.diff(dim=-1),
        sep[...,None].to(xyz.dtype).log1p()/5.,F.one_hot(roles,3).flatten(2).to(xyz.dtype)),-1)
    return Contacts(pair,features.masked_fill(~valid[...,None],0.),native,roles,valid)


def relation_supervision(task, native, left_role, right_role, valid):
    """Semantic supervision for choosing whole structural contacts during training."""
    use = torch.isin(task,task.new_tensor(CONTACT_TASKS))
    global_query = torch.isin(task,task.new_tensor(GLOBAL_TASKS))
    cross = (left_role>0) & (right_role>0) & (left_role!=right_role)
    edge = valid & (native < .8) & (global_query[:,None] | cross)
    return use, edge & use[:,None]


def pack_edges(base, atoms, scores, active, atom_count, reuse_penalty):
    """Pick unique graph edges by adjusted score, then fill vacant slots with singles."""
    b,slots,capacity = base.shape
    batch = torch.arange(b,device=base.device)[:,None]
    counts = scores.new_zeros(b,atom_count)
    accepted = scores.isfinite() & (scores>0.) & active[:,None]
    picks = []
    for _ in range(capacity//2):
        reuse = counts[batch[...,None],atoms].sum(-1)
        adjusted = (scores - reuse_penalty*reuse).masked_fill(~accepted,-torch.inf)
        value,ids = adjusted.topk(min(slots,scores.shape[1]),dim=-1)
        first = atoms[batch,ids]
        valid = value.isfinite()
        counts.scatter_add_(1,first.flatten(1),valid.repeat_interleave(2,dim=-1).to(scores.dtype))
        accepted.scatter_(1,ids,False)
        padded = F.pad(first.masked_fill(~valid[...,None],-1),(0,0,0,slots-first.shape[1]),value=-1)
        picks.append(padded)
    proposed = torch.cat((*picks,base),dim=-1)
    # Preserve the earliest occurrence of each atom and retain pair endpoints.
    repeated = (proposed.unsqueeze(-1) == proposed.unsqueeze(-2)).tril(-1).any(-1)
    visible = (proposed>=0) & ~repeated
    rank = -torch.arange(proposed.shape[-1],device=base.device,dtype=scores.dtype).expand_as(proposed)
    weight,ids = rank.masked_fill(~visible,-torch.inf).topk(capacity,dim=-1)
    result = proposed.gather(-1,ids).masked_fill(~weight.isfinite(),-1)
    return torch.where(active[:,None,None],result,base)


class ContactAwareSelector(nn.Module):
    def __init__(self, base, prompt_width, *, edge_width=48, reuse_penalty=.8):
        super().__init__()
        self.base = base
        self.reuse_penalty = reuse_penalty
        self.gate = _mlp(prompt_width,edge_width,1)
        self.edge_score = _mlp(prompt_width+16,edge_width,1)

    def rank(self, task, graph):
        prompt = self.base.prompt(task)
        context = prompt[:,None,:].expand(-1,graph.features.shape[1],-1)
        scores = self.edge_score(torch.cat((context,graph.features),-1)).squeeze(-1)
        return self.gate(prompt).squeeze(-1), scores

    def select_atoms(self, xyz, elem, resid, role, task, reference, names, capacity):
        from prism.sparse_anchors import select_support

        base = select_support(self.base,xyz,elem,resid,role,task,reference,names,capacity)
        active = self.gate(self.base.prompt(task)).squeeze(-1)>0.
        if not active.any():
            return base
        graph = contact_proposals(xyz,elem,resid,role,reference,names)
        _,scores = self.rank(task,graph)
        return pack_edges(base,graph.atoms,scores.masked_fill(~graph.valid,-torch.inf),
                          active,elem.shape[-1],self.reuse_penalty)
