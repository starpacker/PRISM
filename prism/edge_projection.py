"""Encode task-conditioned relations on the exact, already selected atom coordinates."""

import math

import torch
from torch import nn

from prism.atom_model import TASK_EXPRESSIONS, _mlp
from prism.contact_aware_support import CA_NAME


def selected_pairs(ref,names,resid,role,index,*,cross=None):
    """Mask complete, unique static contacts on the acquired support."""
    ref=ref.flatten(1,2)
    ids=index.flatten(1)
    duplicate=(ids.unsqueeze(-1)==ids.unsqueeze(-2)).tril(-1).any(-1)
    valid=(ids>=0) & (names.flatten(1)==CA_NAME) & ~duplicate
    residues=resid.flatten(1)
    sep=(residues[:,:,None]-residues[:,None,:]).abs()
    roles=role.flatten(1)
    if cross is None:
        cross=(roles==2).any(-1)
    left,right=roles[:,:,None],roles[:,None,:]
    requested=((left==1)&(right==2))|((left==2)&(right==1))
    native=torch.cdist(ref,ref)<.8
    return (native & (sep>=4) & valid[:,:,None] & valid[:,None,:]
            & (~cross[:,None,None] | requested)).triu(1)


class SelectedEdgeGeometry(nn.Module):
    """Combine invariant edge features with a warm-started anchor map."""

    def __init__(self,anchor,active,stats,mean,scale,edge_channels=8):
        super().__init__()
        self.anchor=anchor
        self.width=anchor.width
        self.edge_channels=edge_channels
        self.register_buffer("active",active.bool())
        self.register_buffer("stats",stats)
        self.register_buffer("edge_mean",mean[-edge_channels:].clone())
        self.register_buffer("edge_scale",scale[-edge_channels:].clone())
        self.register_buffer("loss_query",torch.tensor([expr[0]=="loss" for expr in TASK_EXPRESSIONS]))
        self.log_slope=nn.Parameter(torch.tensor(math.log(24.)))
        self.cut_offset=nn.Parameter(torch.zeros(()))
        self.edge_token=_mlp(self.width+5,40,edge_channels)
        self.correction=_mlp(self.width+edge_channels,32,2)
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    @property
    def observable(self):
        return self.anchor.observable

    def read(self,z,task):
        return torch.where(self.active[task,None,None],z[..., :2],self.anchor.read(z,task))

    def relation(self,xyz,ref,names,resid,role,index,task):
        b,t,_,_,_=xyz.shape
        mask=selected_pairs(ref,names,resid,role,index,cross=self.loss_query[task])
        n=mask.shape[-1]
        a,c=torch.triu_indices(n,n,offset=1,device=xyz.device)
        valid=mask[:,a,c]
        count=valid.sum(-1)
        take=max(1,int(count.max()))
        rank=torch.arange(len(a),device=xyz.device,dtype=xyz.dtype).neg().expand_as(valid)
        order=rank.masked_fill(~valid,-torch.inf).topk(take,dim=-1).indices
        known=valid.gather(-1,order)
        left,right=a[order],c[order]
        exact=xyz.flatten(2,3)
        static=ref.flatten(1,2)
        j=torch.arange(b,device=xyz.device)[:,None]
        native=(static[j,left]-static[j,right]).norm(dim=-1)
        ordered=exact.transpose(1,2)
        length=(ordered[j,left]-ordered[j,right]).norm(dim=-1).transpose(1,2)
        native=native[:,None].expand_as(length)
        cutoff=.8+.10*self.cut_offset.tanh()
        close=((cutoff-length)*self.log_slope.exp().clamp(5.,200.)).sigmoid()
        dilation=length-native
        p=self.anchor.prompt(task)
        features=torch.stack((length,native,dilation,dilation.abs(),close),dim=-1)
        token=self.edge_token(torch.cat((features,p[:,None,None].expand(-1,t,take,-1)),-1))
        norm=count.clamp_min(1)[:,None]
        contact=(close*known[:,None]).sum(-1)/norm
        embed=(token*known[:,None,:,None]).sum(2)/norm[...,None]
        initial=torch.where(self.loss_query[task,None],1.-contact,contact).unsqueeze(-1)
        corrected=initial+.20*self.correction(torch.cat((embed,p[:,None].expand(-1,t,-1)),-1))
        normalized=(corrected-self.stats[task,None,0])/self.stats[task,None,1]
        return normalized,self.edge_mean+self.edge_scale*embed.tanh(),count>0

    def forward(self,xyz,ref,elem,names,resid,role,index,task,*,describe=False):
        result=self.anchor(xyz,ref,elem,names,resid,role,index,task,describe=describe)
        z=result[0] if describe else result
        use=self.active[task]
        if not use.any():
            return result
        data=(xyz,ref,names,resid,role,index,task)
        observed,edge,valid=self.relation(*(v[use] for v in data))
        base=z[use]
        g=self.anchor.read(base,task[use])
        measured=torch.where(valid[:,None,None],observed,g)
        variables=torch.where(valid[:,None,None],edge,base[..., -self.edge_channels:])
        hybrid=z.clone()
        hybrid[use]=torch.cat((measured,base[...,2:-self.edge_channels],variables),dim=-1)
        return (hybrid,*result[1:]) if describe else hybrid
