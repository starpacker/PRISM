from prism.v2.conditional_history import widths
from prism.v2.runtime_matched_history import runtime_options
from prism.v2.progressive_projector import proposal_bank
from prism.v2.taskspec import parse_task
from test_progressive_projector import fixture


def test_tangent_kernel_equal_physical_queue_and_legal_encoded_budget():
    _,ref,w=fixture()
    task=parse_task(dict(id="angle",observable=dict(op="torsion",a="A:1:CA",b="A:2:CA",c="A:3:CA",d="A:4:CA"),
                         prediction=dict(type="path",unit="rad",horizon_ns=.5),protocol=dict(observed_history_ns=.4,stride_ns=.1)))
    candidates=proposal_bank(task,ref,w)
    for aux,expected in ((candidates[:1],{(2,2),(1,3)}),(candidates[:2],{(2,1,1),(1,2,1),(1,1,2)})):
        opts=runtime_options(task,aux,w.n_frames,6)
        assert set(opts.values())==expected
        assert all(sum(h)==4 and sum(x*y for x,y in zip(h,widths(task,len(aux))))<=6 for h in opts.values())


def test_deployed_trace_separates_torsion_chart_slots_and_encoded_contract():
    from prism.v2.conditional_history import ConditionalHistoryPolicy
    _,ref,w=fixture()
    task=parse_task(dict(id="angle",observable=dict(op="torsion",a="A:1:CA",b="A:2:CA",c="A:3:CA",d="A:4:CA"),
           prediction=dict(type="path",unit="rad",horizon_ns=.5),protocol=dict(observed_history_ns=.4,stride_ns=.1)))
    policy=ConditionalHistoryPolicy.from_state(dict(schema=1,ranker=None,threshold=0,fixed={},family_fixed={},supported=[]))
    entry=policy.project(task,ref,w,(),state_budget=6).trace[0]
    assert entry['persistent_scalars']==3
    assert entry['encoded_history_scalars']==6
