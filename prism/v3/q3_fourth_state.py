"""Four-float Q3 layouts with causal time statistics or a generated spatial coordinate."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from prism.v3.physical_moment_memory import init_moments
from prism.v3.q3_free_dynamics import _cell, _features, advance_state


TEMPORAL = ("variance","medium")


def initialize(prefix, action, dt, half, medium, auxiliary=None):
    moment = init_moments(prefix,dt,half)
    if action=="variance":
        extra = moment[...,2]
    elif action=="medium":
        extra = init_moments(prefix,dt,(medium,medium))[...,0]
    else:
        extra = np.asarray(auxiliary,dtype=float)
        if extra.shape!=prefix.shape[:-1] or not np.isfinite(extra).all():
            raise ValueError("the spatial layout needs one measured initial auxiliary per window")
    return np.concatenate((moment[...,:2],prefix[...,-1:],extra[...,None]),axis=-1)


def update(state, q, action, dt, half, medium, auxiliary=None):
    base = advance_state(state[...,:3],q,"moments3",dt,half)
    if action=="variance":
        alpha = -np.expm1(-np.log(2.)*dt/half[1])
        extra = (1-alpha)*(state[...,3]+alpha*(q-state[...,1])**2)
    elif action=="medium":
        alpha = -np.expm1(-np.log(2.)*dt/medium)
        extra = state[...,3]+alpha*(q-state[...,3])
    else:
        extra = auxiliary
    return np.concatenate((base,extra[...,None]),axis=-1)


def _prepare(state, edges, action):
    base = _features(state[...,:3],edges)
    extra = state[...,3] - state[...,2] if action=="medium" else state[...,3]
    return np.concatenate((base,extra[...,None]),axis=-1)


def fit_fourth(traces, action, *, width, dt, half, medium, ridge=.001,pooling=32,recursions=(0,1,4,12,24,48)):
    """Fit joint innovations for an evolving spatial coordinate, or scalar Q with deterministic memory."""
    spatial = action not in TEMPORAL
    rows, labels, states = [], [], []
    for q, edges, aux in traces:
        q = np.asarray(q,dtype=float)
        if spatial:
            aux = np.asarray(aux,dtype=float)
            if aux.shape != q.shape or not np.isfinite(aux).all():
                raise ValueError("registered spatial trace is missing or incompatible")
        for phase, depth in enumerate(recursions):
            total = width+depth+1
            if len(q)<total+phase:
                continue
            window = sliding_window_view(q,total)[phase::len(recursions)]
            optional = sliding_window_view(aux,total)[phase::len(recursions),-2:] if spatial else None
            state = initialize(window[:,:-1],action,dt,half,medium,optional[:,0] if spatial else None)
            columns = [window[:,-1]-state[:,2]]
            if spatial:
                columns.append(optional[:,1]-state[:,3])
            labels.append(np.column_stack(columns))
            rows.append(_prepare(state,edges,action))
            states.append(state)
    states = np.concatenate(states)
    x,y = np.concatenate(rows),np.concatenate(labels)
    center,scale,offset = x.mean(0),np.maximum(x.std(0),1e-8),y.mean(0)
    design=(x-center)/scale
    coef=np.linalg.solve(design.T@design+len(x)*ridge*np.eye(x.shape[1]),design.T@(y-offset))
    errors=y-offset-design@coef
    jitter=np.eye(y.shape[1])*1e-12
    global_cov=errors.T@errors/len(x)
    level=states[:,2]
    trend=np.mean(abs(states[:,:2]-level[:,None]),axis=1)
    cuts=np.unique(np.quantile(level,[.1,.3,.5,.7,.9]))
    trends=np.unique(np.quantile(trend,[.25,.5,.75]))
    cells=_cell(states[:,:3],cuts,trends)
    shape=(len(cuts)+1,len(trends)+1)
    weights=np.zeros(shape)
    sums=np.zeros((*shape,y.shape[1],y.shape[1]))
    np.add.at(weights,cells,1.)
    np.add.at(sums,cells,errors[:,:,None]*errors[:,None,:])
    regularized=(sums+pooling*global_cov)/(weights+pooling)[...,None,None]+jitter
    return dict(action=action, width=width,dt=dt,half=list(half),medium=medium, count=len(x),
        center=center.tolist(),scale=scale.tolist(),coef=coef.tolist(),offset=offset.tolist(),
        global_noise=np.linalg.cholesky(global_cov+jitter).tolist(),conditional_noise=np.linalg.cholesky(regularized).tolist(),
        level_edges=cuts.tolist(),trend_edges=trends.tolist())


def generate_fourth(model,prefix,edges,noise,*,aux_start=None,reference=None,conditional=True):
    """Keep exactly four floats per path; sample missing future values inside the loop."""
    prefix,noise=np.asarray(prefix),np.asarray(noise)
    if (prefix.ndim!=2 or prefix.shape[-1]!=model["width"] or noise.ndim!=4 or noise.shape[-1]!=2
            or len(prefix)!=len(noise) or not 0<edges<=np.iinfo(np.uint16).max):
        raise ValueError("rollout requires the registered prefix, edge count, and paired innovations")
    action,dt,half,medium=(model[k] for k in ("action","dt","half","medium"))
    spatial=action not in TEMPORAL
    state=np.broadcast_to(initialize(prefix,action,dt,half,medium,aux_start)[:,None,:],(*noise.shape[:2],4)).copy()
    paths=np.empty(noise.shape[:3],dtype=np.uint16)
    center,scale,coef,offset,global_noise,conditional_noise=(np.asarray(model[k]) for k in
        ("center","scale","coef","offset","global_noise","conditional_noise"))
    if spatial:
        if reference is None or not np.isfinite(reference):
            raise ValueError("need static auxiliary reference to enforce physical support")
        lower,upper=(-reference,1-reference) if action=="native_soft" else (-.8-reference,np.inf)
    clipped=0
    for t in range(noise.shape[2]):
        x=(_prepare(state,edges,action)-center)/scale
        drift=np.einsum("...i,ij->...j",x,coef)+offset
        spread=(conditional_noise[_cell(state[...,:3],model["level_edges"],model["trend_edges"])]
                if conditional else global_noise)
        innovation=np.einsum("...ij,...j->...i",spread,noise[:,:,t,:drift.shape[-1]])
        successor=drift+innovation
        value=np.clip(np.rint((state[...,2]+successor[...,0])*edges),0,edges).astype(np.uint16)
        extra=None
        if spatial:
            candidate=state[...,3]+successor[...,1]
            if not np.isfinite(candidate).all():
                raise FloatingPointError("spatial feedback produced a nonfinite coordinate")
            extra=np.clip(candidate,lower,upper)
            clipped+=np.count_nonzero(extra!=candidate)
        state=update(state,value/edges,action,dt,half,medium,extra)
        paths[...,t]=value
    return paths,dict(aux_updates=paths.size if spatial else 0,aux_clips=int(clipped))
