import torch

from prism.instability_model import RiskModel
from scripts.train_projection_exploration import exploration_strength, projection_overlap


def test_clean_projection_is_exactly_restored_at_zero_exploration():
    torch.manual_seed(8)
    model=RiskModel(12,6,"risk_conditioned")
    s=torch.rand(4,12,4)
    t=torch.rand(4)
    q=torch.arange(4)
    a,_,_=model.setup(s,t,q)
    random=torch.Generator().manual_seed(19)
    exploratory,_,_=model.setup(s,t,q,gumbel_scale=1.25,generator=random)
    restored,_,_=model.setup(s,t,q,gumbel_scale=0.)
    torch.testing.assert_close(a,restored,rtol=0,atol=0)
    assert (exploratory.argmax(1)!=a.argmax(1)).any()
    torch.testing.assert_close(exploratory.sum(1),torch.ones((4,6)))


def test_overlap_only_penalizes_duplicate_support():
    distinct=torch.eye(6)[None]
    same=distinct[:,:,:1].expand(-1,-1,6)
    assert projection_overlap(distinct)==0
    assert projection_overlap(same)==1
    assert exploration_strength(20,20,1.25)==0.
    assert exploration_strength(0,20,1.25)==1.25


def test_projection_query_ablation_keeps_the_correct_readout_query():
    from prism.predictive_routing import PredictiveRouter

    torch.manual_seed(31)
    model=PredictiveRouter(12,6)
    h=torch.randn(2,3,12,10)
    s=torch.randn(2,12,4)
    t=torch.rand(2)
    q=torch.tensor([1,3])
    weights,context,query=model.setup_history(h,s,t,q)
    swapped,kept_context,kept_query=model.setup_history(h,s,t,q,selector_task=(q+1)%4)
    assert not torch.equal(weights,swapped)
    torch.testing.assert_close(kept_context,context)
    torch.testing.assert_close(kept_query,query)
