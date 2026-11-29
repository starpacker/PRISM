"""Task-blind signed-count feedback from a single measured distance or memory."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp

from prism.v3 import t07_count_history as history


def _boundary(cdf,current):
    index = np.asarray(current,dtype=int)[...,None]
    lower = np.take_along_axis(cdf,np.maximum(index-1,0),axis=-1)
    lower = np.where(index>0,lower,0.)
    upper = np.take_along_axis(cdf,index,axis=-1)
    return lower,upper


def rescale_cdf(cdf,current,logits):
    """Tilt probability by increment sign, retaining all original conditional masses."""
    low,mid = _boundary(cdf,current)
    mass = np.concatenate((low,mid-low,1.-mid),axis=-1)
    weights = np.exp(np.clip(logits,-12.,12.))
    low_part = np.minimum(cdf,low)
    mid_part = np.clip(cdf-low,0.,mid-low)
    high_part = np.maximum(cdf-mid,0.)
    cdf = (weights[...,:1]*low_part+weights[...,1:2]*mid_part+weights[...,2:]*high_part)
    result = np.minimum(cdf/(weights*mass).sum(axis=-1,keepdims=True),1.)
    result[...,-1] = 1.
    return result


def _time(history_values,size,decay):
    increments = np.abs(np.diff(history_values.astype(float),axis=-1))/size
    pace = np.zeros(increments.shape[:-1],dtype=float)
    for row in np.moveaxis(increments,-1,0):
        pace += decay*(row-pace)
    return pace


def _logit(value):
    return logit(np.clip(value,1e-8,1.-1e-8))


def _design(mode,state,size,t,d,old,extra,reference):
    level = state[...,-1]/size
    if mode=="geometry":
        x = np.tanh((_logit(extra)-_logit(reference))/2.)
        static = np.broadcast_to(float(np.tanh(_logit(reference)/2.)),x.shape)
    else:
        x = np.tanh(8.*extra)
        static = np.zeros_like(x)
    return np.stack((x,x*x,x*level,x*level*level,x*(t-1),x*((d-2)/2),
                     x*((old-2)/2),x*static,x*np.log1p(size)/4.),axis=-1)


def _distance_design(z,reference,q,change):
    return np.stack((np.ones_like(z),_logit(z),np.broadcast_to(_logit(reference),z.shape),
                     q,change,np.abs(change)),axis=-1)


def fit(base,mode,traces,*,depth,recursions,time_decay,penalty):
    """Fit one-step physical signs and, when present, the soft distance transition."""
    features,baselines,events = [],[],[]
    peer_rows,peer_next,peer_sign = [],[],[]
    for total,size,z,reference in traces:
        q = np.asarray(total,dtype=int)
        table = base.cdf(size,depth)
        for index,extra_depth in enumerate(recursions):
            span = base.spec["width"]+extra_depth+1
            if len(q)<span+index:
                continue
            frames = slice(index,None,len(recursions))
            observed = sliding_window_view(q,span)[frames]
            x,mean = history.initialize(observed[:,:-1],base.spec["decay"])
            t,d,old = history.descriptors(x,mean)
            current = x[:,-1]
            nxt = observed[:,-1]
            sign = np.sign(nxt-current)+1
            if mode=="geometry":
                native = sliding_window_view(z,span)[frames][:,-2:]
                extra = native[:,0]
                peer_rows.append(_distance_design(extra,reference,current/size,(nxt-current)/size))
                peer_next.append(_logit(native[:,1]))
                peer_sign.append(sign)
            else:
                extra = _time(observed[:,:-1],size,time_decay)
            features.append(_design(mode,x,size,t,d,old,extra,reference))
            cdf = table[(current,t,d,old)[:2+depth]]
            low,mid = _boundary(cdf,current)
            baselines.append(np.concatenate((low,mid-low,1.-mid),axis=-1))
            events.append(sign)
    if not events:
        raise ValueError("physical feedback has no legal training transitions")
    x,y,prior = np.concatenate(features),np.concatenate(events),np.concatenate(baselines)
    offset = np.where(prior>0.,np.log(np.maximum(prior,1e-15)),-1e6)
    row = np.arange(len(y))

    def objective(flat):
        weight = flat.reshape(x.shape[-1],3)
        pred = offset+x@weight
        z = logsumexp(pred,axis=-1)
        negative = np.mean(z-pred[row,y])+.5*penalty*np.dot(flat,flat)
        delta = np.exp(pred-z[:,None])
        delta[row,y] -= 1.
        grad = x.T@delta/len(y)+penalty*weight
        return negative,grad.ravel()

    opt = minimize(objective,np.zeros(x.shape[-1]*3),method="L-BFGS-B",jac=True,
                   options={"maxiter":150,"ftol":1e-11})
    if not opt.success:
        raise RuntimeError(f"count feedback fit failed: {opt.message}")
    result = dict(weights=opt.x.reshape(x.shape[-1],3).tolist(),transitions=len(y))
    if mode=="geometry":
        x,z,sign = (np.concatenate(a) for a in (peer_rows,peer_next,peer_sign))
        coef = np.linalg.solve(x.T@x/len(z)+.002*np.eye(x.shape[1]),x.T@z/len(z))
        residual = z-x@coef
        mean = np.mean(residual*residual)
        scales = np.sqrt([(np.square(residual[sign==s]).sum()+32*mean)/((sign==s).sum()+32) for s in range(3)])
        result.update(distance_coef=coef.tolist(),distance_noise=np.maximum(scales,1e-6).tolist())
    return result


def generate(base,model,mode,size,observed,uniforms,noise,*,depth,strength,auxiliary,reference,time_decay):
    """Generate a bounded count and an optional soft distance using 22 dynamic bytes."""
    observed,uniforms,noise = map(np.asarray,(observed,uniforms,noise))
    if (mode not in ("geometry","time") or observed.shape!=(len(uniforms),base.spec["width"])
            or uniforms.ndim!=3 or noise.shape!=uniforms.shape
            or np.any(observed>size) or not np.isfinite(uniforms).all() or not np.isfinite(noise).all()
            or np.any((uniforms<0.)|(uniforms>=1.)) or not np.isfinite(strength) or strength<0.):
        raise ValueError("invalid T07 physical prefix or paired innovation")
    counts,slow = history.initialize(observed,base.spec["decay"])
    if mode=="geometry":
        auxiliary = np.asarray(auxiliary,dtype=float)
        if (auxiliary.shape!=observed.shape or np.any((auxiliary<0.)|(auxiliary>1.))
                or not np.isfinite(auxiliary).all() or not 0.<=reference<=1.):
            raise ValueError("missing or invalid measured soft distance input")
        extra = auxiliary[:,-1]
        peer = np.empty_like(uniforms)
    else:
        extra = _time(observed,size,time_decay)
        peer = None
    shape = uniforms.shape[:2]
    counts = np.broadcast_to(counts[:,None],(*shape,3)).copy()
    slow,extra = [np.broadcast_to(z[:,None],shape).copy() for z in (slow,extra)]
    law,weights = base.cdf(size,depth),np.asarray(model["weights"])
    count_path = np.empty(uniforms.shape,dtype=np.uint16)
    for lead,u in enumerate(np.moveaxis(uniforms,2,0)):
        t,d,old = history.descriptors(counts,slow)
        q = counts[...,-1].astype(int)
        cdf = law[(q,t,d,old)[:2+depth]]
        if strength:
            x = _design(mode,counts,size,t,d,old,extra,reference)
            cdf = rescale_cdf(cdf,q,strength*(x@weights))
        nxt = np.count_nonzero(u[...,None]>=cdf,axis=-1)
        if mode=="geometry":
            sign = np.sign(nxt-q)+1
            x = _distance_design(extra,reference,q/size,(nxt-q)/size)
            scale = np.asarray(model["distance_noise"])[sign]
            extra = expit(np.clip(x@model["distance_coef"]+scale*noise[...,lead],-20.,20.))
            peer[...,lead] = extra
        else:
            extra += time_decay*(np.abs(nxt-q)/size-extra)
        counts[...,:-1] = counts[...,1:]
        counts[...,-1] = nxt
        slow += base.spec["decay"]*(nxt-slow)
        count_path[...,lead] = nxt
    return count_path,peer
