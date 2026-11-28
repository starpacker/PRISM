"""Causal circular dwell state and a factorized physical transition hazard."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from prism.v2.relational_dynamics import wrap
from prism.v3.angular_phase import emit_angles, physical_states


def initialize(history,*,age_cap,decay):
    history=np.asarray(history,dtype=float)
    if history.ndim!=2 or history.shape[1]<2 or not np.isfinite(history).all():
        raise ValueError("dwell state requires finite authorized angle histories")
    theta=history[:,0]
    state=np.column_stack((theta,np.ones_like(theta),np.zeros_like(theta)))
    for x in history[:,1:].T:
        state=update(state,x,age_cap=age_cap,decay=decay)
    return state


def update(state,theta,*,age_cap,decay,keep_activity=False):
    old=state[:,0]
    stable=physical_states(old)==physical_states(theta)
    age=np.where(stable,np.minimum(state[:,1]+1,age_cap),1.)
    activity=state[:,2]
    if not keep_activity:
        activity=activity+(1.-decay)*(np.abs(wrap(theta-old))-activity)
    return np.column_stack((theta,age,activity))


def features(state,static,family):
    theta=state[:,0]
    current=physical_states(theta)
    return np.column_stack((np.sin(theta),np.cos(theta),current,
                            np.log1p(state[:,1]),state[:,2],static,family))


def transition_probabilities(current,leave,destination):
    """Compose independent leave/stay and destination-given-leave estimates."""
    current=np.asarray(current,dtype=int)
    leave=np.asarray(leave,dtype=float)
    destination=np.asarray(destination,dtype=float).copy()
    idx=np.arange(len(current))
    destination[idx,current]=0.
    total=destination.sum(axis=1,keepdims=True)
    if np.any(total<=0):
        raise ValueError("conditional destination must support another physical region")
    result=destination/total*leave[:,None]
    result[idx,current]=1.-leave
    return result


def fit_transition(x,current,following):
    changed=(current!=following)
    config=dict(max_iter=55,max_leaf_nodes=15,learning_rate=.12,min_samples_leaf=80,
                l2_regularization=5.,early_stopping=False,random_state=20261128)
    hazard=HistGradientBoostingClassifier(**config).fit(x,changed)
    destination=HistGradientBoostingClassifier(**config).fit(x[changed],following[changed])
    if not np.array_equal(destination.classes_,np.arange(4)):
        raise ValueError("each physical destination needs R1 support")
    return hazard,destination


def sample_paths(model,history,static,family,draws,*,frozen_activity=False):
    """Update three physical samples using one-step innovations and emitted angles."""
    draws=np.asarray(draws,dtype=float)
    if (draws.ndim!=4 or draws.shape[0]!=len(history) or draws.shape[-1]!=3
            or np.any((draws<0)|(draws>=1)) or not np.isfinite(draws).all()):
        raise ValueError("expected three valid uniforms per physical rollout step")
    windows,samples,steps,_=draws.shape
    settings=dict(age_cap=model["age_cap"],decay=model["decay"])
    ensemble=np.repeat(initialize(history,**settings),samples,axis=0)
    static,family=np.repeat(static,samples,axis=0),np.repeat(family,samples)
    u=draws.reshape(windows*samples,steps,3)
    paths=np.empty((windows*samples,steps))
    for lead in range(steps):
        x=features(ensemble,static,family)
        old=ensemble[:,0]
        current=physical_states(old)
        hazard=model["hazard"].predict_proba(x)[:,1]
        select=u[:,lead,0]
        moves=select<hazard
        state=current.copy()
        if np.any(moves):
            conditional=model["destination"].predict_proba(x[moves])
            p=transition_probabilities(current[moves],np.ones(moves.sum()),conditional)
            cdf=np.cumsum(p,axis=1)
            cdf[:,-1]=1.
            state[moves]=np.sum((select[moves]/hazard[moves])[:,None]>=cdf,axis=1)
        theta=emit_angles(model["emission"],family,old,state,u[:,lead,1],u[:,lead,2])
        ensemble=update(ensemble,theta,keep_activity=frozen_activity,**settings)
        paths[:,lead]=theta
    return paths.reshape(windows,samples,steps)
