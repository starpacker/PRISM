from dataclasses import replace
import numpy as np
import pytest

from prism.v2.context_projector import ContextCandidate
from prism.v2.operators import Structure
from prism.v2.taskspec import parse_task
from prism.v2.progressive_projector import (ProgressiveProjector, action_features, allocate_history,
    candidate_signature, materialize, proposal_bank, support_key)


def fixture(left=4, right=10):
    i=np.arange(1,23)
    coords=np.column_stack((.17*i,.35*np.sin(i),.28*np.cos(i*.85)))
    observed=Structure(np.stack([coords+np.sin(i[:,None]+s)*.005 for s in range(5)]),
        np.full(len(i),12.),i,np.repeat("ALA",len(i)),np.repeat("CA",len(i)),np.repeat("A",len(i)),np.repeat("C",len(i)))
    task=parse_task(dict(id="example",observable=dict(op="distance",a=f"A:{left}:CA",b=f"A:{right}:CA",quantize=-1),
                        prediction=dict(type="first_passage",unit="nm",direction="below",threshold=.8,dwell_ns=.1,horizon_ns=.5),
                        protocol=dict(stride_ns=.1,observed_history_ns=.4)))
    return task,replace(observed,xyz_nm=observed.xyz_nm[:1]),observed


def test_new_proposals_and_features_depend_on_accepted_support():
    task,ref,w=fixture()
    initial=proposal_bank(task,ref,w)
    c=next(candidate for candidate in initial if candidate.node.op=="angle")
    other=next(candidate for candidate in initial if candidate.node.op=="angle" and set(c.atoms).isdisjoint(candidate.atoms))
    second=proposal_bank(task,ref,w,(c,))
    after_other=proposal_bank(task,ref,w,(other,))
    assert {a.node for a in second}!={a.node for a in after_other}
    assert any(a.node not in {v.node for v in initial} for a in second)
    assert all(set(a.atoms).isdisjoint(c.atoms) for a in second)
    same=next(a for a in second if set(a.atoms).isdisjoint(other.atoms))
    assert not np.array_equal(action_features(task,ref,w,(c,),same),action_features(task,ref,w,(other,),same))


def test_stop_only_and_materialization_ignore_caller_candidate_metadata():
    task,ref,w=fixture()
    policy=ProgressiveProjector.from_state(dict(schema=1,models={},support={},thresholds=[0.,0.]))
    out=policy.project(task,ref,w,state_budget=4)
    assert out.auxiliaries==() and out.retained_frames==(4,) and out.state_scalars==4
    assert out.trace[-1]["action"]=="STOP" and not out.target_history.flags.writeable
    c=proposal_bank(task,ref,w)[0]
    corrupted=ContextCandidate("wrong",(),c.node,reference_value=99.)
    actual=materialize(task,ref,w,(corrupted,),state_budget=4)
    assert actual.retained_frames==(2,2) and actual.auxiliaries[0].atoms==c.atoms
    assert actual.auxiliaries[0].reference_value==c.reference_value
    assert not actual.auxiliary_histories[0].flags.writeable
    with pytest.raises(ValueError):
        materialize(task,ref,w,(c,c),state_budget=4)
    with pytest.raises(ValueError):
        policy.project(task,ref,replace(w,xyz_nm=np.repeat(w.xyz_nm,2,axis=0)),state_budget=4)
    assert allocate_history(task,(c,),state_budget=4,observed_frames=1)==(1,1)


def test_fitted_numeric_policy_adds_only_supported_physical_programs_and_is_id_invariant():
    task,ref,w=fixture()
    bank=proposal_bank(task,ref,w)
    c=next(a for a in bank if a.node.op=="angle")
    n=len(action_features(task,ref,w,(),c))
    weights=dict(mean=[0.]*n,scale=[1.]*n,coef=[0.]*n,intercept=1.)
    key=support_key(task,(),c)
    state=dict(schema=1,models={"0":weights},support={key:4},thresholds=[.1,.1])
    out=ProgressiveProjector.from_state(state).project(task,ref,w,state_budget=4)
    assert len(out.auxiliaries)==1 and candidate_signature(out.auxiliaries[0])==candidate_signature(c)
    assert [r["action"] for r in out.trace]==["ADD","STOP"]
    assert out.mapping.dim==2
    alias=parse_task(dict(task.raw,id="arbitrary_destination"))
    assert ProgressiveProjector.from_state(state).project(alias,ref,w,state_budget=4).auxiliaries==out.auxiliaries
    assert ProgressiveProjector.from_state(state).project(task,ref,w,state_budget=4,max_adds=0).retained_frames==(4,)


def test_registered_graph_limit_covers_task_and_newly_induced_programs():
    from prism.v2.progressive_projector import bounded_proposals
    task,ref,w=fixture()
    bank=proposal_bank(task,ref,w)
    initial=bounded_proposals(bank,(),2)
    c=next(a for a in initial if a.node.op=="angle")
    following=proposal_bank(task,ref,w,(c,))
    bounded=bounded_proposals(following,bank,2)
    assert all(sum(a.node.op==op for a in initial)<=2 for op in ("angle","distance","soft_contact"))
    assert any(a.node not in {v.node for v in bank} for a in bounded)
    assert len({a.node for a in bounded})==len(bounded)
