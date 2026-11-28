import numpy as np
import pytest
from dataclasses import replace

from prism.v2.conditional_history import (ConditionalHistoryPolicy, history_options, history_feature_batch,
                                           materialize_history)
from prism.v2.progressive_projector import proposal_bank, materialize, InfeasibleMapping
from test_progressive_projector import fixture


def test_equal_state_reallocation_across_same_molecular_programs():
    task,ref,w=fixture()
    a=proposal_bank(task,ref,w)[0]
    options=history_options(task,(a,),w.n_frames,4)
    assert set(options.values())=={(1,1),(2,2),(3,1),(1,3)}
    moved=materialize_history(task,ref,w,(a,),(1,3),state_budget=4)
    original=materialize(task,ref,w,(a,),state_budget=4)
    assert moved.mapping.variables==original.mapping.variables and moved.state_scalars==original.state_scalars
    assert moved.retained_frames==(1,3) and not moved.auxiliary_histories[0].flags.writeable
    assert moved.target_history.shape==(1,)
    with pytest.raises(InfeasibleMapping):
        materialize_history(task,ref,w,(a,),(2,3),state_budget=4)


def test_no_learned_coverage_uses_legal_base_and_rejects_overlong_observation():
    task,ref,w=fixture()
    p=ConditionalHistoryPolicy.from_state(dict(schema=1,fixed={},family_fixed={},supported=[],ranker=None,threshold=0.))
    a=proposal_bank(task,ref,w)[0]
    result=p.project(task,ref,w,(a,),state_budget=4)
    assert result.retained_frames==(2,2) and result.trace[-1]['action']=='ALLOCATE_HISTORY'
    with pytest.raises(ValueError):
        p.project(task,ref,replace(w,xyz_nm=np.repeat(w.xyz_nm,2,axis=0)),(a,),state_budget=4)


def test_features_distinguish_allocations_and_prefix_dynamics_at_fixed_mapping():
    task,ref,w=fixture()
    a=proposal_bank(task,ref,w)[0]
    y=np.linspace(.2,1,5)[None]
    x=np.broadcast_to(np.linspace(.2,.9,5)[None],y.shape)
    f=history_feature_batch(task,(a,),[y,x],(1,3),(2,2),4)
    flip=history_feature_batch(task,(a,),[y,np.flip(x,axis=1)],(1,3),(2,2),4)
    longer=history_feature_batch(task,(a,),[y,x],(3,1),(2,2),4)
    assert not np.array_equal(f,flip) and not np.array_equal(f,longer)


def test_same_physical_mapping_chooses_a_different_h_for_a_mobile_legal_prefix():
    from prism.v2.conditional_history import scope
    task,ref,observed=fixture()
    quiet=replace(observed,xyz_nm=np.repeat(ref.xyz_nm,observed.n_frames,axis=0))
    xyz=quiet.xyz_nm.copy()
    xyz[:,9,0]+=np.arange(observed.n_frames)*.2
    moving=replace(quiet,xyz_nm=xyz)
    # The target's volatility times proposed H change is the 23rd registered critic feature.
    coef=np.zeros(60)
    coef[22]=-1.
    ranker=dict(mean=np.zeros(60),scale=np.ones(60),coef=coef,intercept=0.)
    cfg=dict(schema=1,ranker=ranker,threshold=.07,fixed={},family_fixed={},supported=[scope(task,())])
    policy=ConditionalHistoryPolicy.from_state(cfg)
    a=policy.project(task,ref,quiet,(),state_budget=4)
    b=policy.project(task,ref,moving,(),state_budget=4)
    assert a.mapping.variables==b.mapping.variables
    assert a.retained_frames==(4,) and b.retained_frames==(1,)
    assert b.target_history.size==b.state_scalars==1
