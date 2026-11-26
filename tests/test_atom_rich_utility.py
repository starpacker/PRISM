import pytest
import torch

from prism.atom_rich import AtomRichModel
from prism.atom_utility import paired_costs, preference_loss, utility_ranking_loss


def fixture():
    generator = torch.Generator().manual_seed(647)
    xyz = torch.randn(3, 3, 21, 3, generator=generator)
    elem = torch.randint(1, 8, (3,21), generator=generator)
    resid = torch.arange(21).expand(3,-1) // 2
    role = torch.zeros_like(elem)
    role[:,2:5], role[:,7:10] = 1,2
    inputs = xyz,elem,resid,role,torch.tensor([3,4,9]),torch.tensor([320.,413.,450.])
    static = dict(reference=torch.randn(3,21,3,generator=generator),
                  names=torch.randint(1,252,(3,21),generator=generator))
    return inputs,static


def test_fixed_rich_support_uses_static_identity_and_only_selected_dynamic_atoms():
    inputs, static = fixture()
    xyz, *other = inputs
    net = AtomRichModel(slots=2,k=4).eval()
    ix = torch.tensor([[[0,1,2,3],[2,4,6,8]]]).expand(3,-1,-1)
    code = net(*inputs, **static, intervention=ix)[2]
    xyz[:,:,10:] += 5
    static['reference'][:,10:] += 10
    static['names'][:,10:] = 0
    moved = net(xyz,*other, **static, intervention=ix,route_role=2-inputs[3])[2]
    torch.testing.assert_close(code,moved,rtol=0,atol=0)
    static['reference'][:,1] += 3
    assert not torch.allclose(code,net(*inputs, **static, intervention=ix)[2])
    static['names'][:,1] = 251
    other_names = net(*inputs, **static, intervention=ix)[2]
    static['names'][:,1] = 0
    assert not torch.allclose(other_names,net(*inputs, **static, intervention=ix)[2])


@pytest.mark.parametrize("mode",["aligned","wide"])
def test_rich_rigid_invariance_independent_for_reference_and_frames(mode):
    inputs, static = fixture()
    xyz, *rest = inputs
    model = AtomRichModel(mode,slots=2,k=4).eval()
    rotated = xyz @ torch.linalg.qr(torch.randn(3,3,3,3)).Q + torch.randn(3,3,1,3)
    ref = static['reference'] @ torch.linalg.qr(torch.randn(3,3,3)).Q + torch.randn(3,1,3)
    torch.manual_seed(68)
    old = model(*inputs, **static, horizon=3, draws=2)
    torch.manual_seed(68)
    new = model(rotated,*rest,names=static['names'],reference=ref,horizon=3,draws=2)
    for before,after in zip(old,new):
        torch.testing.assert_close(before,after,atol=1e-5,rtol=1e-4)


def test_offline_future_target_is_detached_and_gle_receives_gradient():
    inputs, static = fixture()
    net = AtomRichModel(slots=2,k=4)
    _,ix,_ = net(*inputs, **static)
    future = torch.randn(3,2,21,3,requires_grad=True)
    loss = net.latent_forecast_loss(inputs,future,[1,4],index=ix,**static)
    loss.backward()
    assert torch.isfinite(loss) and net.dynamics.frequency.grad.abs().sum() > 0
    assert future.grad is None


def test_pair_preferences_update_scores_in_the_direction_of_lower_cost():
    scores = torch.zeros(1,1,4,requires_grad=True)
    a,b = torch.tensor([[[0,2]]]),torch.tensor([[[1,3]]])
    loss,_ = preference_loss(scores,a,b,torch.tensor([.1]),torch.tensor([1.0]))
    loss.backward()
    assert (scores.grad[0,0,[0,2]] < 0).all() and (scores.grad[0,0,[1,3]] > 0).all()


def test_paired_noise_and_detached_utility_only_train_router():
    inputs,static = fixture()
    net = AtomRichModel(slots=2,k=4)
    _,ix,_ = net(*inputs, **static)
    labels = torch.tensor([1.,-.5,0.],requires_grad=True)
    a,b = paired_costs(net,inputs,labels,ix,ix,3,2,static)
    torch.testing.assert_close(a,b,atol=0,rtol=0)
    loss,_ = utility_ranking_loss(net,inputs,labels,**static,horizon=3,return_stats=True)
    loss.backward()
    assert labels.grad is None
    assert sum(p.grad.abs().sum() for p in net.router.parameters() if p.grad is not None) > 0
    assert all(p.grad is None for p in net.dynamics.parameters())
    assert all(p.grad is None for p in net.encoder.parameters())
    net.eval()
    with pytest.raises(ValueError, match='training'):
        utility_ranking_loss(net,inputs,labels,**static)
