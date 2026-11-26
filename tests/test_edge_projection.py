import torch

from prism.edge_projection import SelectedEdgeGeometry, selected_pairs
from prism.contact_aware_support import CA_NAME
from prism.sparse_anchors import AnchorGeometry


def example():
    ref=torch.tensor([[[[0.,0.,0.],[.6,0.,0.],[0.,0.,0.],[.6,0.,0.]]]])
    index=torch.tensor([[[0,5,0,5]]])
    meta=(torch.ones_like(index),torch.full_like(index,CA_NAME),index,torch.tensor([[[1,2,1,2]]]),index)
    return ref,meta


def test_selected_edges_deduplicate_and_ignore_unrelated_queries():
    ref,(elem,names,resid,role,index)=example()
    selected=selected_pairs(ref,names,resid,role,index)
    assert int(selected.sum())==1
    both_a=role.clone().fill_(1)
    assert int(selected_pairs(ref,names,resid,both_a,index).sum())==1
    role[..., 1::2]=0
    assert int(selected_pairs(ref,names,resid,role,index).sum())==1


def test_edge_geometry_uses_coordinates_and_preserves_inactive_anchor_path():
    ref,meta=example()
    ref=ref.expand(-1,4,-1,-1).clone()
    meta=tuple(x.expand(-1,4,-1).clone() for x in meta)
    points=ref[:,None].expand(-1,2,-1,-1,-1).clone()
    points[:,1,:,[1,3],0]=1.
    anchor=AnchorGeometry(32)
    active=torch.zeros(10,dtype=torch.bool)
    active[1]=True
    stats=torch.stack((torch.zeros(10,2),torch.ones(10,2)),dim=1)
    model=SelectedEdgeGeometry(anchor,active,stats,torch.zeros(30),torch.ones(30))
    task=torch.tensor([1])
    z=model(points,ref,*meta,task)
    expected=model.read(z,task)[0,:,0]
    assert expected[0]>.97 and expected[1]<.03
    changed=model(-points+5,-ref+7,*meta,task)
    torch.testing.assert_close(z,changed,atol=5e-6,rtol=1e-5)
    task=torch.tensor([2])
    torch.testing.assert_close(model(points,ref,*meta,task),anchor(points,ref,*meta,task))
    assert torch.isfinite(model(points,ref,*meta[:-1],torch.full_like(meta[-1],-1),task)).all()


def test_prefix_loss_uses_hard_dwell_and_preserves_smooth_gradient():
    from prism.trajectory_distillation import event_prefix_loss

    path = torch.full((2, 1, 17, 2),.23)
    truth = torch.full((2, 17, 2),.23)
    truth[:,1:4,0] = .35
    path.requires_grad_()
    # The second row is a continuous task and cannot enter the event loss.
    task = torch.tensor([6, 1])
    value = event_prefix_loss(path,truth,task,torch.ones(2,1),[4,8,12],.035)
    torch.testing.assert_close(value,torch.tensor(.5))
    value.backward()
    assert path.grad[0].abs().sum() > 0
    assert path.grad[1].abs().sum() == 0
