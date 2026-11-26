import numpy as np
import torch

from prism.atom_model import AtomModel
from scripts.audit_atom_dynamics import conditional_means, forecast_case, task_summary


def test_common_noise_subtraction_agrees_with_exact_one_step_and_memory_isolation():
    torch.manual_seed(12)
    model = AtomModel(slots=2, k=3)
    dynamics = model.dynamics
    history = torch.randn(3,3,4)
    temp = torch.tensor([320.,413.,450.])
    full, reduced, persistent = conditional_means(dynamics, history,temp,(1,4,8,16))
    matrix,_ = dynamics.transition()
    state = torch.stack([history[:,-1]-dynamics.equilibrium,history[:,-1]-history[:,-2],
                         history[:,-2]-history[:,0]],-1)
    truth = torch.einsum("cj,bcj->bc", matrix[:,0],state) + dynamics.equilibrium
    torch.testing.assert_close(full[:,0],truth)
    torch.testing.assert_close(persistent[:,3], history[:,-1])
    assert (full-reduced).abs().max() > .0001
    history[:,0] = history[:,1]
    f,r,_ = conditional_means(dynamics,history,temp,(1,4))
    torch.testing.assert_close(f,r)
    torch.manual_seed(31)
    f2,r2,_ = conditional_means(dynamics,history,temp,(1,4))
    torch.testing.assert_close(f,f2)
    torch.testing.assert_close(r,r2)


def test_future_replacement_changes_only_diagnostic_truth():
    torch.manual_seed(17)
    net = AtomModel(slots=2,k=4).eval()
    xyz = torch.randn(3,3,16,3)
    inputs = (xyz,torch.ones(3,16,dtype=torch.long),torch.arange(16).expand(3,-1),
              torch.zeros(3,16,dtype=torch.long),torch.tensor([3,7,9]),torch.full((3,),413.))
    future = torch.randn(3,2,16,3)
    a = forecast_case(net,inputs,future,(1,4),{})
    b = forecast_case(net,inputs,5*future,(1,4),{})
    for name in ("full","zero_aux","persistence","indices"):
        torch.testing.assert_close(a[name],b[name])
    assert not torch.allclose(a["truth"],b["truth"])


def test_proteins_contribute_equally_and_empty_event_tasks_remain_visible():
    def row(protein,seed,case,full):
        return dict(protein=protein,seed=seed,time=case,query="test",task=3,
                    fold="replica",slot=0,horizon_ns=1,full_mae=full,
                    zero_aux_mae=.75,persistence_mae=1.,aux_shift=.1,
                    target=int(case==0))
    rows = [row("a",s,t,.2) for s in (8,10) for t in (0,1,2)] + [row("b",8,0,.8)]
    result = task_summary(rows, "replica",3,1)
    assert result["cases"] == 4 and result["proteins"] == 2 and result["positive_cases"] == 2
    assert np.isclose(result["full_relative_persistence"],.5)
    assert np.isclose(result["paired_full_minus_zero_aux"],-.25)
    assert task_summary(rows,"replica",7,1)["cases"] == 0
