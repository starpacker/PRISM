"""Bound and evolve contacts outside the registered Q3 target edge set."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import linear_sum_assignment
from scipy.special import expit

from prism.v3 import q3_compact_control as compact
from prism.v3 import q3_partition_memory as memory
from prism.v3.q3_anchored_bundle import _design, _rate, _ridge
from prism.v3.q3_free_dynamics import _cell


def match(chosen, alternatives, edges, length, tolerance):
    """Match all original pairs or declare no strict region control."""
    chosen, alternatives = np.asarray(chosen,dtype=int),np.asarray(alternatives,dtype=int)
    if len(chosen)==0 or len(alternatives)<len(chosen):
        return None
    separation = np.searchsorted([8,16,32],np.diff(edges,axis=1)[:,0],side="right")
    gap = np.abs(length[chosen,None]-length[alternatives])
    eligible = (gap<=tolerance)&(separation[chosen,None]==separation[alternatives])
    rows, columns = linear_sum_assignment(np.where(eligible,gap,1e6))
    if len(rows)!=len(chosen) or not np.all(eligible[rows,columns]):
        return None
    return alternatives[columns]


def candidate_bank(static, prefix, edges, boundary, cutoff, *, side, width, prior_gap, tolerance):
    """Choose independent edge supports using only the reference and legal prefix."""
    n = len(static)
    a,b = np.triu_indices(n,4)
    pairs = np.column_stack((a,b))
    length = np.linalg.norm(static[a]-static[b],axis=-1)
    known = np.zeros((n,n),dtype=bool)
    known[edges[:,0],edges[:,1]] = True
    exterior = (length>=cutoff)&(length<cutoff+prior_gap)&~known[a,b]
    own = ((a+b>=n-1)==bool(side))
    anchors = np.unique(edges[boundary])
    attached = np.isin(a,anchors)|np.isin(b,anchors)
    options = np.flatnonzero(exterior&own&attached)
    alternate = np.flatnonzero(exterior&~own)
    keep = min(width,len(options))
    if keep<4:
        return {},{}
    margin = options[np.argsort(length[options],kind="stable")[:keep]]
    p,y = pairs[options].T
    soft = expit((cutoff-np.linalg.norm(prefix[:,p]-prefix[:,y],axis=-1))/.05)
    target = (np.linalg.norm(prefix[:,edges[:,0]]-prefix[:,edges[:,1]],axis=-1)<cutoff).mean(axis=1)
    change = np.diff(target)
    controls = np.column_stack((np.ones(len(target)-2),target[1:-1],change[:-1]))
    candidate_change = np.diff(soft,axis=0)[:-1]
    left = candidate_change-controls@_ridge(controls,candidate_change,1e-6)
    right = change[1:]-controls@_ridge(controls,change[1:],1e-6)
    leverage = np.abs(left.T@right/len(right))/np.sqrt(np.mean(left*left,axis=0)+.002)
    directed = options[np.lexsort((length[options],-leverage))[:keep]]
    swap = match(directed,alternate,pairs,length,tolerance)
    support = {"margin":margin,"directed":directed}
    if swap is not None:
        support["swap"] = swap
    return {k:pairs[v] for k,v in support.items()}, {k:length[v] for k,v in support.items()}


def _check(contacts, expected, capacity):
    contacts = np.asarray(contacts)
    if (contacts.shape!=expected or not 0<capacity<=np.iinfo(np.uint16).max
            or not np.isfinite(contacts).all() or np.any(contacts!=np.rint(contacts))
            or np.any((contacts<0)|(contacts>capacity))):
        raise ValueError("invalid independent exterior contact count")
    return contacts


def initialize(base,total,first,external,edges,selected,capacity,*,half):
    counts,means=compact.initialize(total,first,edges,selected,base["dt"],base["half"])
    external = _check(external,np.shape(total),capacity)
    history = external/capacity
    ema = history[...,0].copy()
    rate = _rate(base["dt"],half)
    for value in np.moveaxis(history[...,1:],-1,0):
        ema += rate*(value-ema)
    return (np.concatenate((counts,external[...,-1,None].astype(np.uint16)),axis=-1),
            np.concatenate((means,ema[...,None]),axis=-1))


def _features(counts,means,edges,selected,capacity):
    values = memory.joint_values(counts[...,0],counts[...,1],edges,selected)
    state = np.concatenate((means[...,:2],values),axis=-1)
    level = counts[...,2]/capacity
    return state,np.stack((level,means[...,2]-level),axis=-1),level


def fit(base,traces,*,half,recursions,ridge,noise_scale):
    rows,additional,errors,following = [],[],[],[]
    center,scale,coef,offset = (np.asarray(base[k]) for k in ("center","scale","coef","offset"))
    for total,first,extra,edges,selected,capacity in traces:
        for phase,depth in enumerate(recursions):
            span = base["width"]+depth+1
            if len(total)<span+phase:
                continue
            t,a,b = (sliding_window_view(series,span)[phase::len(recursions)] for series in (total,first,extra))
            counts,means = initialize(base,t[:,:-1],a[:,:-1],b[:,:-1],edges,selected,capacity,half=half)
            state,z,current = _features(counts,means,edges,selected,capacity)
            x = (memory.features(state,edges)-center)/scale
            delta = memory.joint_values(t[:,-1],a[:,-1],edges,selected)-state[:,2:]
            rows.append(x)
            additional.append(z)
            errors.append(delta-(x@coef+offset))
            following.append(b[:,-1]/capacity-current)
    design = _design(np.concatenate(rows))
    z,y,exterior = (np.concatenate(v) for v in (additional,errors,following))
    projection = _ridge(design,z,1e-9)
    residual = z-design@projection
    spread = np.maximum(residual.std(axis=0),1e-6)
    residual /= spread
    learned = _ridge(residual,y,ridge)
    augmented = np.column_stack((design,residual))
    outside = _ridge(augmented,exterior,ridge)
    other_noise = y-residual@learned
    outside_noise = exterior-augmented@outside
    correlation = _ridge(other_noise,outside_noise,1e-8)
    sigma = max(float(np.std(outside_noise-other_noise@correlation)),1e-8)
    return dict(half=half,project=projection.tolist(),norm=spread.tolist(),added=learned.tolist(),
                outside=outside.tolist(),shared_noise=correlation.tolist(),sigma=sigma*noise_scale,transitions=len(y))


def rollout(base,extension,total,first,external,edges,selected,capacity,noise,*,strength):
    total,noise = np.asarray(total),np.asarray(noise)
    if (total.ndim!=2 or total.shape[1]!=base["width"] or noise.ndim!=4 or noise.shape[-1]!=3
            or len(noise)!=len(total) or not np.isfinite(noise).all() or not np.isfinite(strength)):
        raise ValueError("invalid external contact rollout protocol")
    counts,means = initialize(base,total,first,external,edges,selected,capacity,half=extension["half"])
    rates = -np.expm1(-np.log(2.)*base["dt"]/np.asarray([*base["half"],extension["half"]]))
    counts,means = [np.broadcast_to(x[:,None],(*noise.shape[:2],3)).copy() for x in (counts,means)]
    center,scale,coef,offset,spread = (np.asarray(base[k]) for k in (
        "center","scale","coef","offset","conditional_noise"))
    result = np.empty((*noise.shape[:3],3),dtype=np.uint16)
    for lead,innovation in enumerate(np.moveaxis(noise,2,0)):
        state,z,current = _features(counts,means,edges,selected,capacity)
        x = (memory.features(state,edges)-center)/scale
        design = _design(x)
        residual = (z-design@extension["project"])/extension["norm"]
        cell = _cell(state[...,(0,2)],base["level_edges"],base["trend_edges"])
        drift = np.einsum("...i,ij->...j",x,coef)+offset
        stochastic = np.einsum("...ij,...j->...i",spread[cell],innovation[...,:2])
        proposal = state[...,2:]+drift+stochastic
        if strength:
            proposal += strength*(residual@extension["added"])
        target = np.clip(np.rint(proposal[...,0]*edges),0,edges).astype(int)
        desired = np.rint(proposal[...,1]*edges+target*(selected/edges))
        native = np.clip(desired,np.maximum(0,target-(edges-selected)),np.minimum(target,selected))
        outside = np.concatenate((design,residual),axis=-1)@extension["outside"]
        signal = current+outside+stochastic@extension["shared_noise"]+extension["sigma"]*innovation[...,2]
        peer = np.clip(np.rint(signal*capacity),0,capacity)
        means[...,:2] += rates[:2]*(memory.joint_values(target,native,edges,selected)-means[...,:2])
        means[...,2] += rates[2]*(peer/capacity-means[...,2])
        counts[...,0],counts[...,1],counts[...,2] = target,native,peer
        result[...,lead,:] = counts
    return result
