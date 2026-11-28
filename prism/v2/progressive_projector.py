"""Grow a physical mapping from a task, a static structure and its licensed prefix."""
from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np

from prism.v2.context_projector import ContextCandidate, GainRanker, candidate_indices, encode_context, propose_context
from prism.v2.operators import MappingSpec, Node, Variable, angle, atom, contact_fraction, distance, execute
from prism.v2.query_projector import _operand_supports as operand_supports, project_query


class InfeasibleMapping(ValueError):
    """An explicit physical mapping is unavailable under the current topology or budget."""


def _validate(task,reference,observed):
    if reference.n_frames!=1 or not 1<=observed.n_frames<=task.protocol.history_frames:
        raise ValueError("expected one static frame and a legal observation prefix")
    if any(not np.array_equal(getattr(reference,k),getattr(observed,k)) for k in
           ("mass","residue_index","residue_name","atom_name","chain_id","element")):
        raise ValueError("static reference and permitted observation have different atom identities")


def _bind(reference,node,name):
    if node.op not in ("angle","distance","soft_contact"):
        raise InfeasibleMapping("unsupported auxiliary operator")
    try:
        atoms=tuple(sorted({i for support in operand_supports(node,reference) for i in support}))
    except ValueError as exc:
        raise InfeasibleMapping("auxiliary could not bind on the supplied topology") from exc
    if not atoms:
        raise InfeasibleMapping("auxiliary has empty physical support")
    value=float(execute(node,reference)[0])
    if not np.isfinite(value) or (node.op=="distance" and value<=0):
        raise ValueError("auxiliary has invalid reference geometry")
    return ContextCandidate(name,atoms,node,"progressive",value)


def allocate_history(task,auxiliaries,*,observed_frames,state_budget):
    """Allocate physical frames per channel under both the stored-time and encoded scalar budgets."""
    if any(isinstance(i,(bool,np.bool_)) or not isinstance(i,(int,np.integer)) or i<1
           for i in (observed_frames,state_budget)) or observed_frames>task.protocol.history_frames:
        raise ValueError("invalid frame count or encoded state budget")
    k=len(auxiliaries)
    if k>2 or k+1>task.budget.max_dim:
        raise InfeasibleMapping("mapping exceeds the dimensionality budget")
    target_dim=2 if task.observable.op=="torsion" else 1
    if state_budget<target_dim+k:
        raise InfeasibleMapping("insufficient state budget for even one frame of each coordinate")
    limit=min(observed_frames,1+int(np.floor((task.budget.max_history_ns+1e-12)/task.protocol.stride_ns)))
    if k==0:
        return (min(limit,state_budget//target_dim),)
    if k==1:
        h=min(limit,state_budget//(1+target_dim))
        return h,h
    return (min(limit,(state_budget-2)//target_dim),1,1)


@dataclass(frozen=True)
class ProgressiveProjection:
    mapping: MappingSpec
    auxiliaries: tuple
    target_history: np.ndarray
    auxiliary_histories: tuple
    retained_frames: tuple
    state_scalars: int
    trace: tuple
    target_atoms: tuple


def materialize(task,reference,observed,auxiliaries,*,state_budget):
    """Rebind explicitly supplied physical programs on the true task and current static atom table."""
    _validate(task,reference,observed)
    hs=allocate_history(task,auxiliaries,observed_frames=observed.n_frames,state_budget=state_budget)
    target=project_query(task,observed,retained_frames=hs[0])
    rebound=tuple(_bind(reference,c.node,c.name) for c in auxiliaries)
    atoms=set()
    for c in rebound:
        if c.node==task.observable or not atoms.isdisjoint(c.atoms):
            raise InfeasibleMapping("auxiliaries must be distinct from the target program and each other atom-disjoint")
        atoms.update(c.atoms)
    mapping=MappingSpec((*target.mapping.variables,*(Variable(f"aux{i+1}",c.node) for i,c in enumerate(rebound))),
        schema=task.schema,provenance=dict(target.mapping.provenance,retained_frames_by_variable=hs,
            auxiliary_atoms=tuple(c.atoms for c in rebound),auxiliary_reference_values=tuple(c.reference_value for c in rebound)))
    if not task.budget.allows(mapping,(max(hs)-1)*task.protocol.stride_ns):
        raise InfeasibleMapping("compiled mapping exceeds the original TaskSpec budget")
    values=[target.values[:,0].copy()]
    for c,h in zip(rebound,hs[1:],strict=True):
        v=execute(c.node,replace(observed,xyz_nm=observed.xyz_nm[-h:])).copy()
        if not np.isfinite(v).all():
            raise ValueError("nonfinite auxiliary within retained state")
        values.append(v)
    for v in values:
        v.flags.writeable=False
    cost=(2 if task.observable.op=="torsion" else 1)*hs[0]+sum(hs[1:])
    return ProgressiveProjection(mapping,rebound,values[0],tuple(values[1:]),hs,cost,(),target.atom_indices)


def _graph_nodes(reference,anchors,excluded):
    """Name physical neighborhoods around two graph centers, then point to their spatial neighbors."""
    ca=np.flatnonzero(reference.atom_name=="CA")
    chains={str(chain):list(ca[reference.chain_id[ca]==chain]) for chain in np.unique(reference.chain_id[ca])}
    free=[]
    for ids in chains.values():
        for position in range(1,len(ids)-1):
            region=ids[position-1:position+2]
            if not set(region)&excluded and np.all(np.diff(reference.residue_index[region])==1):
                free.append(int(ids[position]))
    if len(free)<1:
        return
    xyz=reference.xyz_nm[0]
    center=np.mean(xyz[np.asarray(anchors)],axis=0)
    ordered=sorted(free,key=lambda i:(np.linalg.norm(xyz[i]-center),i))
    roots=[ordered[0],max(free,key=lambda i:(np.linalg.norm(xyz[i]-xyz[ordered[0]]),-i))]
    if len(anchors)>1:
        roots.append(min(free,key=lambda i:(np.linalg.norm(xyz[i]-xyz[anchors[-1]]),i)))
    for root in dict.fromkeys(roots):
        chain=str(reference.chain_id[root])
        ids=chains[chain]
        if len({reference.residue_index[i] for i in ids})!=len(ids):
            continue
        m=ids.index(root)
        def segment(position):
            region=ids[max(0,position-1):position+2]
            if len(region)!=3 or not np.all(np.diff(reference.residue_index[region])==1) or set(region)&excluded:
                return ()
            return tuple(region)
        def point(region):
            return atom(chain=chain,resseq=reference.residue_index[list(region)],name="CA")
        first=segment(m)
        if first:
            yield "local_bend",angle(*(point((i,)) for i in first))
        neighbors=[(index,i) for index,i in enumerate(ids) if abs(index-m)>=4 and i not in excluded and segment(index)]
        if not first or not neighbors:
            continue
        j,_=min(neighbors,key=lambda item:(np.linalg.norm(xyz[item[1]]-xyz[root]),item[0]))
        second=segment(j)
        yield "regional_span",distance(point(first),point(second),quantize=-1)
        yield "regional_contact",contact_fraction(point(first),point(second),cutoff_nm=.8,softness_nm=.15)


def proposal_bank(task,reference,observed,selected=()):
    """Bind new supports around the task initially and around the most recent accepted variable thereafter."""
    _validate(task,reference,observed)
    bound=project_query(task,reference)
    if len(selected)>1:
        return ()
    chosen=tuple(_bind(reference,c.node,c.name) for c in selected)
    used={a for c in chosen for a in c.atoms}
    pool={}
    def insert(name,node):
        if node==task.observable or node in pool:
            return
        c=_bind(reference,node,name)
        if set(c.atoms)&used:
            return
        mapping=MappingSpec((*bound.mapping.variables,*(Variable(f"aux{i+1}",v.node) for i,v in enumerate((*chosen,c)))),schema=task.schema)
        if task.budget.allows(mapping,0.):
            pool[node]=c
    if not chosen:
        ca=np.flatnonzero(reference.atom_name=="CA")
        if len(ca):
            try:
                local=propose_context(reference,bound,expanded=True)
            except ValueError as exc:
                if "query has no physical context candidates" not in str(exc) and "one unambiguous alpha carbon" not in str(exc):
                    raise
                local=()
            for i in candidate_indices(local,"typed"):
                insert(local[i].name,local[i].node)
    else:
        # Preserve eligible query-relative programs and extend from the newly accepted molecular support.
        for c in proposal_bank(task,reference,observed):
            insert(c.name,c.node)
    anchors=chosen[-1].atoms if chosen else bound.atom_indices
    for name,node in _graph_nodes(reference,anchors,used):
        insert(name,node)
    return tuple(pool.values())


def bounded_proposals(bank,initial_bank,per_operator):
    """Keep the original task template and a graph or newly induced support per operator."""
    if per_operator!=2:
        raise ValueError("this bounded policy was registered with two programs per operator")
    initial={c.node for c in initial_bank}
    generated={"local_bend","regional_span","regional_contact"}
    output=[]
    for op in ("distance","angle","soft_contact"):
        same=[c for c in bank if c.node.op==op]
        if not same:
            continue
        fixed=same[0]
        novel=next((c for c in same if c.node!=fixed.node and
                    (c.node not in initial if initial else c.name in generated)),None)
        if novel is None:
            novel=next((c for c in same if c.node!=fixed.node),None)
        output.append(fixed)
        if novel is not None:
            output.append(novel)
    return tuple(output)


def candidate_signature(candidate):
    shape=[]
    for child in candidate.node.args:
        if isinstance(child,Node):
            selector=child.args[0]
            explicit=len(selector.residues)+len(selector.positions)
            shape.append("p" if explicit==1 else "g")
    return candidate.node.op+"/"+",".join(sorted(shape))


def support_key(task,selected,candidate):
    context=candidate_signature(selected[-1]) if selected else "target"
    return "|".join((task.observable.op,task.prediction.type,context,candidate_signature(candidate)))


def feature_batch(task,reference,target_atoms,selected,candidate,target,auxiliary,previous=None):
    """Shared physical critic features for batched legal prefixes and individually bound programs."""
    y=np.asarray(target,dtype=float)
    x=np.asarray(auxiliary,dtype=float)
    if x.shape!=y.shape or y.ndim!=2 or not np.isfinite(y).all():
        raise ValueError("expected aligned finite physical prefix arrays [batch, time]")
    n,width=x.shape
    if not 1<=width<=task.protocol.history_frames:
        raise ValueError("illegal feature observation length")
    x=encode_context(x[...,None],(candidate,))[...,0]
    torsion=task.observable.op=="torsion"
    if torsion:
        z=np.stack((np.sin(y),np.cos(y)),axis=-1)
    else:
        z=y[...,None]
    def corr(v,w):
        v=v-v.mean(axis=1,keepdims=True)
        w=w-w.mean(axis=1,keepdims=True)
        d=(v*v).sum(axis=1,keepdims=True)**.5*(w*w).sum(axis=1)**.5
        c=(v[...,None]*w).sum(axis=1)
        return np.max(np.abs(np.divide(c,d,out=np.zeros_like(c),where=d>1e-12)),axis=1)
    def center(indices):
        return reference.xyz_nm[0,np.asarray(indices)].mean(axis=0)
    ca=set(candidate.atoms);ta=set(target_atoms)
    xyz=reference.xyz_nm[0,np.asarray(candidate.atoms)]
    op=candidate.node.op
    flags=np.asarray([torsion,task.observable.op=="distance",task.observable.op=="gyration",
                    task.prediction.direction=="above",task.prediction.direction=="below",bool(selected),
                    op=="angle",op=="distance",op=="soft_contact"],dtype=float)
    geometry=[np.log1p(len(ca)),len(ca&ta)/len(ca),np.linalg.norm(center(target_atoms)-xyz.mean(axis=0)),
        np.linalg.norm(xyz-xyz.mean(axis=0),axis=1).mean(),float(candidate.reference_value),np.log1p(len(ta)),
        task.protocol.stride_ns,task.prediction.horizon_ns,task.prediction.dwell_ns]
    prev_features=np.zeros((n,8))
    if selected:
        last=selected[-1]
        prv=encode_context(np.asarray(previous,dtype=float)[...,None],(last,))[...,0]
        if prv.shape!=x.shape:
            raise ValueError("incumbent trajectory must be aligned to candidate prefix")
        prev_features=np.column_stack((np.repeat(np.linalg.norm(center(last.atoms)-xyz.mean(axis=0)),n),
              np.repeat(np.log1p(len(last.atoms)),n),np.repeat(last.node.op=="angle",n),np.repeat(last.node.op=="distance",n),
              prv.std(axis=1),prv[:,-1]-prv[:,0],corr(x,prv[...,None]),corr(prv,z)))
    margin=np.zeros(n) if task.prediction.threshold is None else (y[:,-1]-task.prediction.threshold)
    motion=np.column_stack((x[:,-1],x.mean(axis=1),x.std(axis=1),x[:,-1]-x[:,0],
                            np.linalg.norm(z.std(axis=1),axis=1),np.linalg.norm(z[:,-1]-z[:,0],axis=1),corr(x,z),margin))
    static=np.broadcast_to(np.r_[flags,geometry],(n,len(flags)+len(geometry)))
    return np.column_stack((static,motion,prev_features,motion*torsion,motion*(op=="soft_contact"),prev_features*(op=="distance")))


def action_features(task,reference,observed,selected,candidate):
    _validate(task,reference,observed)
    bound=project_query(task,reference)
    last=execute(selected[-1].node,observed)[None] if selected else None
    return feature_batch(task,reference,bound.atom_indices,selected,candidate,execute(task.observable,observed)[None],
                         execute(candidate.node,observed)[None],last)[0]


@dataclass(frozen=True)
class ProgressiveProjector:
    models: dict
    support: dict
    thresholds: tuple
    proposal_limit: int | None = None

    @classmethod
    def from_state(cls,state):
        if state.get("schema") not in (1,2) or len(state["thresholds"])!=2:
            raise ValueError("unknown progressive policy state")
        models={int(k):GainRanker(np.asarray(v["mean"]),np.asarray(v["scale"]),np.asarray(v["coef"]),float(v["intercept"]))
                for k,v in state["models"].items()}
        limit=state.get("proposal_limit") if state["schema"]==2 else None
        if state["schema"]==2 and limit!=2:
            raise ValueError("unrecognized bounded graph policy")
        return cls(models,dict(state["support"]),tuple(map(float,state["thresholds"])),limit)

    def project(self,task,reference,observed,*,state_budget,max_adds=2):
        _validate(task,reference,observed)
        if isinstance(max_adds,bool) or not isinstance(max_adds,(int,np.integer)) or not 0<=max_adds<=2:
            raise ValueError("max_adds must be 0, 1 or 2")
        selected=[]
        trace=[]
        bound=project_query(task,reference)
        target=None
        initial_bank=()
        stop_reason="configured_limit"
        for stage in range(max_adds):
            budget_width=(2 if task.observable.op=="torsion" else 1)+len(selected)+1
            if len(selected)+2>task.budget.max_dim or budget_width>state_budget:
                stop_reason="budget"
                break
            if stage not in self.models:
                stop_reason="no_trained_stage"
                break
            bank=proposal_bank(task,reference,observed,selected)
            if self.proposal_limit is not None:
                complete=bank
                bank=bounded_proposals(bank,initial_bank,self.proposal_limit)
                if stage==0:
                    initial_bank=complete
            scored=[]
            available=[c for c in bank if support_key(task,selected,c) in self.support]
            if not available:
                stop_reason="no_supported_program"
                trace.append(dict(action="STOP",reason=stop_reason,proposed=len(bank),supported=0))
                break
            if target is None:
                target=execute(task.observable,observed)[None]
            prior=execute(selected[-1].node,observed)[None] if selected else None
            for c in available:
                feat=feature_batch(task,reference,bound.atom_indices,selected,c,target,execute(c.node,observed)[None],prior)
                scored.append(float(self.models[stage].predict(feat)[0]))
            best=int(np.argmax(scored))
            record=dict(proposed=len(bank),supported=len(available),gain=scored[best],threshold=self.thresholds[stage],
                        name=available[best].name,atoms=available[best].atoms,operator=available[best].node.op)
            if scored[best]<=self.thresholds[stage]:
                trace.append(dict(action="STOP",reason="estimated_gain",**record))
                break
            selected.append(available[best])
            trace.append(dict(action="ADD",**record))
        if not trace or trace[-1]["action"]!="STOP":
            trace.append(dict(action="STOP",reason=stop_reason))
        return replace(materialize(task,reference,observed,selected,state_budget=state_budget),trace=tuple(trace))
