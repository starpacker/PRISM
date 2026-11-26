"""Use measured pair distance when both query operands survived hard selection."""

import torch
from torch import nn

from prism.atom_model import TASK_EXPRESSIONS
from prism.contact_aware_support import CA_NAME


def selected_pair_distance(xyz, elem, names, role, index):
    """Measure a unique selected alpha-carbon pair, accepting shared slot copies."""
    ids = index.flatten(1)
    available = (ids >= 0) & (names.flatten(1) == CA_NAME) & (elem.flatten(1) == 2)
    membership = (role.flatten(1)[:,None] == ids.new_tensor([1,2])[None,:,None]) & available[:,None]
    maximum = ids[:,None].masked_fill(~membership,-1).amax(-1)
    minimum = ids[:,None].masked_fill(~membership,torch.iinfo(ids.dtype).max).amin(-1)
    visible = ((maximum == minimum) & (maximum >= 0)).all(-1)
    choice = membership.to(torch.int64).argmax(-1)
    batch = torch.arange(len(xyz),device=xyz.device)
    ordered = xyz.flatten(2,3).transpose(1,2)
    value = (ordered[batch,choice[:,0]]-ordered[batch,choice[:,1]]).norm(dim=-1)
    return value.masked_fill(~visible[:,None],0.), visible


class SelectedPairGeometry(nn.Module):
    """Enforce consistency of measured pair coordinates at projection time."""

    def __init__(self, base, stats):
        super().__init__()
        self.base = base
        self.width = base.width
        self.register_buffer("stats",stats.detach().clone())
        self.register_buffer("pair_query",torch.tensor([expr[1]=="pair" for expr in TASK_EXPRESSIONS]))

    @property
    def observable(self):
        return self.base.observable

    def read(self,z,task):
        return z[...,:2]

    def forward(self, xyz, reference, elem, names, resid, role, index, task, *, describe=False):
        result = self.base(xyz,reference,elem,names,resid,role,index,task,describe=describe)
        z = result[0] if describe else result
        estimate = self.base.read(z,task)
        distance, seen = selected_pair_distance(xyz,elem,names,role,index)
        visible = self.pair_query[task] & seen
        observed = (distance[...,None]-self.stats[task,None,0])/self.stats[task,None,1]
        physical = torch.where(visible[:,None,None],observed,estimate)
        combined = torch.cat((physical,z[...,2:]),dim=-1)
        return (combined,*result[1:]) if describe else combined
