"""Raw-atom model incorporating static reference coordinates and atom names.

Reference, role and name features retain atom-index provenance. The sparse
encoder only sees its gathered support in all four frames (three observed and
one static reference), including when a different task selects that support.
"""

import math

import torch
from torch import nn
import torch.nn.functional as F

from prism.atom_model import AtomModel, AtomRouter, _anchor_ids, _atom_static, _distances, _mlp


def _geometry(xyz, reference, valid, role):
    """Independent-frame invariants from generic local and shared atom landmarks.

    xyz is [B,S,T,K,3]. The final group of features compares like atom pairs
    across the observed and reference structures. No frame alignment is used.
    """
    b, slots, time, n, _ = xyz.shape
    all_xyz = torch.cat([xyz,reference[:,:,None]], dim=2)
    local_ids = _anchor_ids(valid)
    local_xyz = all_xyz.gather(3,local_ids.clamp_max(n-1)[:,:,None,:,None].expand(-1,-1,time+1,-1,3))
    local = _distances(all_xyz,local_xyz,(local_ids < n)[:,:,None,None])
    flat = all_xyz.transpose(1,2).flatten(2,3)
    flat_valid = valid.flatten(1)
    flat_roles = role.flatten(1)
    total = slots * n
    # Two shared topology anchors plus one landmark from each declared operand,
    # if that operand is present in the hard support.
    anchors = [_anchor_ids(flat_valid,2)]
    identity = torch.arange(total,device=xyz.device).expand(b,-1)
    for tag in (1,2):
        eligible = flat_valid & (flat_roles == tag)
        anchors.append(identity.masked_fill(~eligible,total).amin(-1,keepdim=True))
    shared_ids = torch.cat(anchors,dim=-1)
    shared_xyz = flat.gather(2,shared_ids.clamp_max(total-1)[:,None,:,None].expand(-1,time+1,-1,3))
    shared = _distances(all_xyz,shared_xyz[:,None],(shared_ids < total)[:,None,None,None])
    distances = torch.cat([local,shared],-1)
    observed, native = distances[:,:,:time], distances[:,:,time:]
    return torch.cat([observed,native.expand_as(observed),observed-native],-1)


class ReferenceRouter(AtomRouter):
    def __init__(self,width,slots):
        super().__init__(width,slots)
        self.names = nn.Embedding(252,6,padding_idx=0)
        self.keys = _mlp(12+4+6+3*24,width,width)

    def forward(self,xyz,elem,resid,role,prompt,reference,names):
        valid = elem >= 0
        geometry = _geometry(xyz[:,None],reference[:,None],valid[:,None],role[:,None])[:,0]
        geometry = geometry.transpose(1,2).flatten(-2)
        static = torch.cat([_atom_static(elem,resid,self.element),self.role(role.clamp(0,2)),
                            self.names(names)],-1)
        atoms = self.keys(torch.cat([static,geometry],-1))
        keys = atoms.transpose(1,2)
        query = self.slots[None] + self.query(prompt)[:,None]
        preliminary = (query @ keys * self.scale).masked_fill(~valid[:,None],-torch.inf)
        context = preliminary.softmax(-1) @ atoms
        return ((query+self.refine(context)) @ keys * self.scale).masked_fill(~valid[:,None],-torch.inf)


class ReferenceGeometry(nn.Module):
    def __init__(self,width,slots):
        super().__init__()
        self.element = nn.Embedding(120,6,padding_idx=0)
        self.names = nn.Embedding(252,6,padding_idx=0)
        self.point = _mlp(12+6+3+24,width,width)
        self.pool_queries = nn.Parameter(torch.randn(slots,width)/math.sqrt(width))
        self.values = nn.Linear(width,2)

    def forward(self,xyz,elem,resid,role,index,gate,reference,names,*,wide):
        batch = torch.arange(len(elem),device=elem.device)[:,None,None]
        selected = index.clamp_min(0)
        valid = index >= 0
        coords = xyz.transpose(1,2)[batch,selected].transpose(2,3)
        selected_role = role[batch,selected]
        geometry = _geometry(coords,reference[batch,selected],valid,selected_role)
        static = torch.cat([_atom_static(elem[batch,selected],resid[batch,selected],self.element),
                            self.names(names[batch,selected]),
                            F.one_hot(selected_role.clamp(0,2),3).to(xyz.dtype)],-1)
        point = self.point(torch.cat([static[:,:,None].expand(-1,-1,xyz.shape[1],-1,-1),geometry],-1))
        values = self.values(point)
        if wide:
            logits = torch.einsum("btkh,sh->bstk",point[:,0],self.pool_queries)
        else:
            logits = torch.einsum("bstkh,sh->bstk",point,self.pool_queries)
        weight = logits.masked_fill(~valid[:,:,None],torch.finfo(logits.dtype).min).softmax(-1)
        weight = weight * valid[:,:,None]
        if gate is not None:
            weight = weight * gate[:,:,None]
        return (weight[...,None]*values).sum(-2).transpose(1,2).flatten(2)


class AtomRichModel(AtomModel):
    def __init__(self,mode="aligned",n_tasks=10,*,slots=4,k=8,width=32):
        super().__init__(mode,n_tasks,slots=slots,k=k,width=width)
        self.router = ReferenceRouter(width,slots) if mode != "wide" else None
        self.encoder = ReferenceGeometry(width,slots)

    @staticmethod
    def _metadata(inputs,reference,names):
        xyz,elem,*_ = inputs
        if reference is None:
            # No static structure was supplied. Use only the first licensed
            # history frame as the geometric comparison in this configuration.
            reference = xyz[:,0]
        if names is None:
            names = torch.zeros_like(elem)
        return reference,names

    def route_scores(self,inputs,*,reference=None,names=None,route_task=None,route_role=None):
        if self.mode == "wide":
            raise ValueError("all-atom baseline has no router")
        xyz,elem,resid,role,task,_ = inputs
        reference,names = self._metadata(inputs,reference,names)
        selected_task = task if route_task is None else route_task
        selected_role = role if route_role is None else route_role
        prompt = self._prompt(selected_task)
        if self.mode == "universal":
            selected_role,prompt = torch.zeros_like(role),torch.zeros_like(prompt)
        return self.router(xyz,elem,resid,selected_role,prompt,reference,names)

    def _support(self,inputs,reference,names,route_task,route_role,intervention,exploration):
        xyz,elem,_,role,_,_ = inputs
        wide = self.mode == "wide"
        if isinstance(intervention,torch.Tensor):
            expected = (len(elem),1,elem.shape[1]) if wide else (len(elem),self.slots,self.k)
            if intervention.shape != expected:
                raise ValueError(f"expected fixed support shape {expected}")
            index = intervention
            batch = torch.arange(len(elem),device=elem.device)[:,None,None]
            if ((index < -1) | (index >= elem.shape[1])).any():
                raise ValueError("fixed support index outside topology")
            if ((index >= 0) & (elem[batch,index.clamp_min(0)] < 0)).any():
                raise ValueError("fixed support includes padding")
            if wide:
                all_ids = torch.arange(elem.shape[1],device=elem.device).expand_as(elem).masked_fill(elem<0,-1)
                if not torch.equal(index[:,0],all_ids):
                    raise ValueError("wide fixed support must include all valid atoms")
            return index,None
        if wide:
            if intervention is not None:
                raise ValueError("all-atom baseline has no sparse intervention")
            index = torch.arange(elem.shape[1],device=elem.device).expand_as(elem)
            return index.masked_fill(elem < 0,-1)[:,None],None
        scores = self.route_scores(inputs,reference=reference,names=names,
                                   route_task=route_task,route_role=route_role)
        ranked = scores
        if self.training and exploration:
            u = torch.rand_like(scores).clamp(1e-6,1-1e-6)
            ranked = scores - exploration*(-u.log()).log()
        n = scores.shape[-1]
        value, index = ranked.topk(min(n,self.k),dim=-1)
        index = index.masked_fill(~value.isfinite(),n).sort(-1).values
        index = F.pad(index.masked_fill(index==n,-1),(0,max(0,self.k-n)),value=-1)
        if intervention == "remove_distal":
            return self._replace_distal(xyz,elem,role,index),None
        if intervention is not None:
            if intervention != "remove_slot" and not intervention.startswith("remove_slot:"):
                raise ValueError(f"unknown intervention {intervention}")
            slot = 0 if intervention == "remove_slot" else int(intervention.split(":")[1])
            if not 0 <= slot < self.slots:
                raise ValueError("invalid slot")
            index[:,slot] = -1
        gate = None
        if self.training:
            logits = scores.log_softmax(-1).gather(-1,index.clamp_min(0)).masked_fill(index < 0,0.)
            gate = 1 + (logits - logits.detach())
        return index,gate

    def forward(self,xyz,elem,resid,role,task,temp,*,reference=None,names=None,horizon=16,
                draws=1,exploration=0.,route_task=None,route_role=None,intervention=None):
        if xyz.ndim != 4 or xyz.shape[1] != 3 or xyz.shape[-1] != 3:
            raise ValueError("expected exactly three raw atom frames")
        if min(horizon,draws) < 1:
            raise ValueError("positive horizon and draws required")
        inputs = xyz,elem,resid,role,task,temp
        reference,names = self._metadata(inputs,reference,names)
        index,gate = self._support(inputs,reference,names,route_task,route_role,intervention,exploration)
        history = self.encoder(xyz,elem,resid,role,index,gate,reference,names,wide=self.mode=="wide")
        generated = self.dynamics(history,temp,horizon,draws)
        return self.decode(generated,task,temp),index,history[:,-1]

    def latent_forecast_loss(self,inputs,future_xyz,steps,*,reference=None,names=None,index=None,draws=2):
        """Development-only stopped targets on the same atom support.

        future_xyz has one frame per strictly increasing forecast offset in
        steps (in 1 ns units). Index is normally the supervised forward's map.
        The full generated path is computed before the target encoder executes.
        """
        if not self.training:
            raise ValueError("latent forecast loss is training-only")
        xyz,elem,resid,role,_,temp = inputs
        steps = tuple(int(t) for t in steps)
        if (not steps or min(steps)<1 or tuple(sorted(set(steps)))!=steps or
                future_xyz.shape != (len(elem),len(steps),elem.shape[1],3) or xyz.shape[1]!=3):
            raise ValueError("forecast target must match positive ordered offsets and atom topology")
        reference,names = self._metadata(inputs,reference,names)
        index,_ = self._support(inputs,reference,names,None,None,index,0.)
        wide = self.mode == "wide"
        history = self.encoder(xyz,elem,resid,role,index,None,reference,names,wide=wide)
        generated = self.dynamics(history,temp,steps[-1],draws)[:,:,[t-1 for t in steps]]
        with torch.no_grad():
            target = self.encoder(future_xyz.detach(),elem,resid,role,index,None,reference,names,wide=wide)
            scale = target.std((0,1),unbiased=False).clamp_min(.08)
        error = ((generated-target[:,None])/scale).abs().mean()
        spread = .5*((generated-generated.roll(1,1))/scale).abs().mean() if draws>1 else 0.
        # Both across-case spread and within-case temporal change are required:
        # topology/name-only constant paths cannot satisfy the latter floor.
        sd = (history.var((0,1),unbiased=False)+1e-8).sqrt()
        motion = (history.diff(dim=1).square().mean((0,1))+1e-8).sqrt()
        guard = (1-sd/.15).relu().mean() + (1-motion/.015).relu().mean()
        return error-spread + .12*guard
