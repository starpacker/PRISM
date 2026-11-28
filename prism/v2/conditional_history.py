"""Select per-variable retention from a legal prefix while fixing the physical mapping."""
from __future__ import annotations
from dataclasses import dataclass,replace
import numpy as np

from prism.v2.context_projector import GainRanker,encode_context
from prism.v2.operators import execute
from prism.v2.progressive_projector import (InfeasibleMapping,allocate_history,candidate_signature,materialize)
from prism.v2.query_projector import project_query


def widths(task,k):
    return (2 if task.observable.op=="torsion" else 1,)+(1,)*k


def history_options(task,auxiliaries,observed_frames,state_budget):
    """Deduplicate feasible allocations in stable order; the legacy default wins ties."""
    default=allocate_history(task,auxiliaries,observed_frames=observed_frames,state_budget=state_budget)
    k=len(auxiliaries)
    dims=widths(task,k)
    limit=min(observed_frames,1+int(np.floor((task.budget.max_history_ns+1e-12)/task.protocol.stride_ns)))
    options={"legacy":default}
    def add(name,hs):
        hs=tuple(hs)
        if hs not in options.values():
            options[name]=hs
    add("short",(1,)*(k+1))
    if k==0:
        add("two",(min(2,default[0]),))
    for j,name in enumerate(("target_priority","first_aux_priority","second_aux_priority")[:k+1]):
        allocation=[1]*(k+1)
        remaining=state_budget-sum(dims)
        for idx in (j,*(i for i in range(k+1) if i!=j)):
            extra=min(limit-1,remaining//dims[idx])
            allocation[idx]+=extra
            remaining-=extra*dims[idx]
        add(name,allocation)
    if k==2:
        h=[1,1,1]
        leftover=state_budget-sum(dims)
        for _ in range(limit-1):
            for j in (1,2):
                if leftover>0:
                    h[j]+=1
                    leftover-=1
        h[0]+=min(limit-1,leftover//dims[0])
        add("balanced_aux",h)
    return options


def scope(task,auxiliaries,*,broad=False):
    query=(task.observable.op,task.prediction.type)
    tail=(str(len(auxiliaries)),) if broad else tuple(candidate_signature(c) for c in auxiliaries)
    return "|".join((*query,*tail))


def materialize_history(task,reference,observed,auxiliaries,retained_frames,*,state_budget):
    """Bind the original M and return only the newly requested per-variable suffixes."""
    baseline=materialize(task,reference,observed,auxiliaries,state_budget=state_budget)
    hs=tuple(retained_frames)
    if len(hs)!=len(baseline.mapping.variables) or any(isinstance(h,(bool,np.bool_)) or not isinstance(h,(int,np.integer))
                           or h<1 or h>observed.n_frames for h in hs):
        raise InfeasibleMapping("invalid per-variable retained frames")
    cost=sum(h*d for h,d in zip(hs,widths(task,len(auxiliaries)),strict=True))
    if cost>state_budget or not task.budget.allows(baseline.mapping,(max(hs)-1)*task.protocol.stride_ns):
        raise InfeasibleMapping("per-variable histories exceed the state or stored-time budget")
    if hs==baseline.retained_frames:
        return baseline
    target=project_query(task,observed,retained_frames=hs[0]).values[:,0].copy()
    aux=tuple(execute(c.node,replace(observed,xyz_nm=observed.xyz_nm[-h:])).copy() for c,h in
              zip(baseline.auxiliaries,hs[1:],strict=True))
    for v in (target,*aux):
        if not np.isfinite(v).all():
            raise ValueError("nonfinite retained physical geometry")
        v.flags.writeable=False
    mapping=replace(baseline.mapping,provenance=dict(baseline.mapping.provenance,retained_frames=hs[0],
                                                retained_frames_by_variable=hs))
    return replace(baseline,mapping=mapping,target_history=target,auxiliary_histories=aux,retained_frames=hs,state_scalars=cost)


def history_feature_batch(task,auxiliaries,values,allocation,legacy,budget):
    """Describe the physical prefix and how much of each channel the proposed allocation keeps."""
    arrays=tuple(np.asarray(v,dtype=float) for v in values)
    batch,width=arrays[0].shape
    if not 1<=width<=task.protocol.history_frames or any(x.shape!=(batch,width) or not np.isfinite(x).all() for x in arrays):
        raise ValueError("expected aligned licensed physical prefixes")
    op=task.observable.op
    is_angle=op=="torsion"
    descriptors=(is_angle,op=="distance",op=="gyration",task.prediction.direction=="below",task.prediction.direction=="above",
                 task.prediction.dwell_ns,task.prediction.horizon_ns,len(auxiliaries),budget)
    result=[np.broadcast_to(np.asarray(descriptors,dtype=float),(batch,len(descriptors)))]
    target=arrays[0]
    ztarget=np.stack((np.sin(target),np.cos(target)),axis=-1) if is_angle else target[...,None]
    centered=ztarget-ztarget.mean(axis=1,keepdims=True)
    for j in range(3):
        if j>=len(arrays):
            result.append(np.zeros((batch,17)))
            continue
        c=None if j==0 else auxiliaries[j-1]
        z=ztarget if c is None else encode_context(arrays[j][...,None],(c,))
        h=allocation[j]
        hz=z[:,-h:]
        magnitude=lambda a:np.linalg.norm(a,axis=-1)
        change=h-legacy[j]
        variation=magnitude(z.std(axis=1))
        recent=magnitude(z[:,-1]-z[:,0])
        offset=magnitude(z[:,-1]-z.mean(axis=1))
        delta=z-z.mean(axis=1,keepdims=True)
        cov=np.einsum("bhi,bhj->bij",delta,centered)
        norm=np.linalg.norm(delta,axis=1)[...,None]*np.linalg.norm(centered,axis=1)[:,None,:]
        corr=np.abs(np.divide(cov,norm,out=np.zeros_like(cov),where=norm>1e-12)).max(axis=(1,2))
        const=np.broadcast_to(np.asarray((h,change,j==0,c is not None and c.node.op=="angle",c is not None and c.node.op=="distance",
             c is not None and c.node.op=="soft_contact",0 if c is None else np.log1p(len(c.atoms)))),(batch,7))
        result.append(np.column_stack((const,variation,recent,offset,corr,magnitude(hz[:,-1]-hz.mean(axis=1)),
                 magnitude(hz.std(axis=1)),variation*change,recent*change,offset*change,corr*change)))
    return np.column_stack(result)


@dataclass(frozen=True)
class ConditionalHistoryPolicy:
    fixed: dict
    family_fixed: dict
    supported: frozenset
    ranker: GainRanker | None
    threshold: float
    equal_fixed: dict
    equal_family_fixed: dict

    @classmethod
    def from_state(cls,state):
        if state.get("schema")!=1:
            raise ValueError("unrecognized conditional-history policy")
        r=state.get("ranker")
        ranker=GainRanker(np.asarray(r["mean"]),np.asarray(r["scale"]),np.asarray(r["coef"]),r["intercept"]) if r else None
        return cls(dict(state["fixed"]),dict(state["family_fixed"]),frozenset(state["supported"]),ranker,float(state["threshold"]),
                   dict(state.get("equal_fixed",{})),dict(state.get("equal_family_fixed",{})))

    def decide(self,detailed,broad,options,features,*,mode="learned",equal_names=()):
        if mode not in ("learned","raw","mapping_fixed","family_fixed","legacy","short","equal_learned","equal_fixed"):
            raise ValueError("unknown history policy mode")
        equal=mode.startswith("equal_")
        allowed=tuple(n for n in options if n in equal_names) if equal else tuple(options)
        if not allowed:
            raise InfeasibleMapping("no exact-cost allocations are feasible")
        fixed=self.equal_fixed if equal else self.fixed
        family=self.equal_family_fixed if equal else self.family_fixed
        broad_choice=family.get(broad,"legacy")
        preferred=fixed.get(detailed,broad_choice)
        baseline=preferred if preferred in allowed else broad_choice if broad_choice in allowed else allowed[0]
        method={"legacy":"legacy","short":"short","mapping_fixed":baseline,"equal_fixed":baseline,"family_fixed":broad_choice}
        if mode in method:
            choice=method[mode]
            return (choice if choice in allowed else allowed[0]),baseline,{}
        if detailed not in self.supported or self.ranker is None:
            return baseline,baseline,{}
        gains={name:0. if name=="legacy" else float(self.ranker.predict(np.asarray(features[name])[None])[0]) for name in allowed}
        best=max(gains,key=gains.get)
        threshold=0. if mode=="raw" else self.threshold
        return (best if gains[best]-gains[baseline]>threshold else baseline),baseline,gains

    def project(self,task,reference,observed,auxiliaries,*,state_budget,mode="learned"):
        baseline=materialize(task,reference,observed,auxiliaries,state_budget=state_budget)
        aux=baseline.auxiliaries
        options=history_options(task,aux,observed.n_frames,state_budget)
        dims=widths(task,len(aux))
        amounts={n:sum(d*h for d,h in zip(dims,v,strict=True)) for n,v in options.items()}
        equal_names=[n for n,v in amounts.items() if v==max(amounts.values())]
        detailed,broad=scope(task,aux),scope(task,aux,broad=True)
        features={}
        if detailed in self.supported and self.ranker is not None and mode in ("learned","raw","equal_learned"):
            physical=[execute(v.node,observed)[None] for v in baseline.mapping.variables]
            features={n:history_feature_batch(task,aux,physical,h,options["legacy"],state_budget)[0] for n,h in options.items()}
        choice,fixed,gains=self.decide(detailed,broad,options,features,mode=mode,equal_names=equal_names)
        result=baseline if options[choice]==baseline.retained_frames else materialize_history(
                    task,reference,observed,aux,options[choice],state_budget=state_budget)
        audit=dict(action="ALLOCATE_HISTORY",mode=mode,chosen=choice,comparison=fixed,
                   threshold=self.threshold,supported=detailed in self.supported,
                   options={n:list(h) for n,h in options.items()},predicted_gain=gains,encoded_history_scalars=result.state_scalars,
                   persistent_scalars=sum(result.retained_frames))
        return replace(result,trace=(audit,))
