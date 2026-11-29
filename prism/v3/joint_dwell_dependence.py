"""Marginal-preserving paired physical departures for the signed angular dwell kernel."""

import numpy as np
from scipy.optimize import minimize

from prism.v3 import angular_censor, angular_dwell, angular_phase


def _simultaneous(p,q,log_odds):
    """Solve the Bernoulli odds-ratio equation in its feasible interval."""
    a = np.expm1(log_odds)
    r = 1.+a
    b = 1.+a*(p+q)
    c = r*p*q
    discriminant = np.maximum(b*b-4.*a*c,0.)
    root = np.sqrt(discriminant)
    denom = b+root
    result = np.divide(2.*c,denom,out=np.zeros_like(c),where=(denom>0.)&(b>=0.))
    negative = np.divide(b-root,2.*a,out=np.zeros_like(c),where=(b<0.)&(a!=0.))
    result = np.where(b<0.,negative,result)
    return np.clip(result,np.maximum(p+q-1.,0.),np.minimum(p,q)),root,r


def probabilities(p,q,log_odds):
    """Return probabilities for neither, A only, B only and both."""
    p,q,z = np.broadcast_arrays(np.asarray(p,dtype=float),np.asarray(q,dtype=float),np.asarray(log_odds,dtype=float))
    joint,_,_ = _simultaneous(p,q,np.clip(z,-6.,6.))
    return np.stack((np.maximum(1.-p-q+joint,0.),p-joint,q-joint,joint),axis=-1)


def features(mode,state,static):
    """Symmetric site-pair geometry and currently retained physical quantities."""
    ones = np.ones(len(state))
    if mode=="global":
        return ones[:,None]
    distance,separation = static.T
    result = np.column_stack((ones,np.exp(-distance),np.log1p(distance),np.log1p(separation)/4.))
    if mode=="static":
        return result
    if mode!="state":
        raise ValueError("unknown paired departure feature family")
    theta,age,mobility = np.moveaxis(state,-1,0)
    core = angular_phase.physical_states(theta)
    log_age = np.log1p(np.abs(age))
    activity = np.tanh(4.*mobility)
    gap_count = (core==angular_phase.GAP).sum(axis=-1)
    signed = (age<0.).sum(axis=-1)
    side = np.column_stack((np.min(log_age,axis=1),np.ptp(log_age,axis=1),activity.mean(1),np.min(activity,axis=1),
                            gap_count,signed,np.cos(theta[:,0]-theta[:,1]),core[:,0]==core[:,1]))
    return np.column_stack((result,side,side[:,:4]*np.exp(-distance)[:,None]))


def predict_log_odds(x,model):
    z = np.clip((x-model["center"])/model["scale"],-5.,5.)
    z[:,0] = 1.
    return np.clip(z@model["coef"],-6.,6.)


def fit(x,marginals,events,weight,*,penalty):
    """Estimate dependence with independent frozen Bernoulli laws as margins."""
    x,marginals,events,weight = map(np.asarray,(x,marginals,events,weight))
    weight = weight/weight.sum()
    center = weight@x
    scale = np.maximum(np.sqrt(weight@((x-center)**2)),1e-3)
    z = np.clip((x-center)/scale,-5.,5.)
    z[:,0] = 1.
    p,q = np.clip(marginals.T,1e-8,1.-1e-8)
    one,two = events.T
    orientation = np.where(one==two,1.,-1.)
    baseline = np.where(one,p,q)
    baseline = np.where(one&two,0.,np.where(one|two,baseline,1.-p-q))

    def objective(coef):
        raw = z@coef
        eta = np.clip(raw,-6.,6.)
        both,root,r = _simultaneous(p,q,eta)
        observed = np.maximum(baseline+orientation*both,1e-15)
        value = -weight@np.log(observed)+.5*penalty*np.dot(coef,coef)
        derivative = r*(p-both)*(q-both)/np.maximum(root,1e-12)
        slope = -weight*orientation*derivative/observed
        slope[np.abs(raw)>=6.] = 0.
        return value,z.T@slope+penalty*coef

    result = minimize(objective,np.zeros(z.shape[-1]),jac=True,method="L-BFGS-B",
                      options={"ftol":1e-12,"maxiter":100})
    if not result.success:
        raise ValueError(f"physical paired odds fitting failed: {result.message}")
    return dict(center=center.tolist(),scale=scale.tolist(),coef=result.x.tolist())


def observations(base,history,site_static,family,future):
    """Teacher-only native one-step states, probabilities and paired departures."""
    settings = dict(age_cap=base["age_cap"],decay=base["decay"])
    state = angular_censor.initialize(history.reshape(-1,history.shape[-1]),
                                      signed=base["signed"],**settings)
    s,f = site_static.reshape(len(state),-1),family.ravel()
    snapshots,probs,events = [],[],[]
    for theta in np.moveaxis(future,-1,0):
        x,_ = angular_censor.history_features(state,s,f,legacy_cap=base["legacy_cap"])
        snapshots.append(state.reshape(-1,2,3))
        probs.append(base["hazard"].predict_proba(x)[:,1].reshape(-1,2))
        changed = angular_phase.physical_states(state[:,0])!=angular_phase.physical_states(theta.ravel())
        events.append(changed.reshape(-1,2))
        state = angular_censor.advance(state,theta.ravel(),**settings)
    return tuple(np.concatenate(v) for v in (snapshots,probs,events))


def rollout(base,model,mode,history,site_static,family,geometry,draws,*,strength):
    """Advance two 24-byte native states using the pair copula on departures."""
    history,draws = np.asarray(history),np.asarray(draws,dtype=float)
    if (history.ndim!=3 or history.shape[1]!=2 or draws.ndim!=5 or draws.shape[0]!=len(history)
            or draws.shape[-2:]!=(2,3) or np.any((draws<0.)|(draws>=1.))
            or not np.isfinite(draws).all()):
        raise ValueError("invalid dual angular prefix or innovations")
    windows,samples,steps,_,_ = draws.shape
    settings = dict(age_cap=base["age_cap"],decay=base["decay"])
    init = angular_censor.initialize(history.reshape(-1,history.shape[-1]),signed=base["signed"],**settings)
    state = np.repeat(init.reshape(-1,2,3),samples,axis=0).reshape(-1,3)
    static = np.repeat(site_static,samples,axis=0).reshape((len(state),site_static.shape[-1]))
    root = np.repeat(family,samples,axis=0).ravel()
    geometry = np.repeat(geometry,samples,axis=0)
    u = draws.reshape(windows*samples,steps,2,3)
    path = np.empty((windows*samples,steps,2))
    for lead in range(steps):
        x,legacy = angular_censor.history_features(state,static,root,legacy_cap=base["legacy_cap"])
        theta = state[:,0]
        current = angular_phase.physical_states(theta)
        hazard = base["hazard"].predict_proba(x)[:,1].reshape(-1,2).copy()
        draw = u[:,lead,:,0]
        if strength:
            log_odds = strength*predict_log_odds(features(mode,state.reshape(-1,2,3),geometry),model)
            p,q = hazard.T
            both = probabilities(p,q,log_odds)[:,3]
            dep_a = draw[:,0]<p
            true = np.divide(both,p,out=np.zeros_like(p),where=p>0.)
            false = np.divide(q-both,1.-p,out=np.zeros_like(p),where=p<1.)
            hazard[:,1] = np.clip(np.where(dep_a,true,false),0.,1.)
        threshold = hazard.ravel()
        select = draw.ravel()
        moving = select<threshold
        region = current.copy()
        if moving.any():
            p = base["destination"].predict_proba(legacy[moving])
            law = angular_dwell.transition_probabilities(current[moving],np.ones(moving.sum()),p)
            cdf = np.cumsum(law,axis=1)
            cdf[:,-1] = 1.
            region[moving] = np.sum((select[moving]/threshold[moving])[:,None]>=cdf,axis=1)
        new = angular_phase.emit_angles(base["emission"],root,theta,region,
                    u[:,lead,:,1].ravel(),u[:,lead,:,2].ravel())
        path[:,lead] = new.reshape(-1,2)
        state = angular_censor.advance(state,new,**settings)
    return path.reshape(windows,samples,steps,2).transpose(0,3,1,2)
