import torch

from prism.contact_aware_support import contact_proposals, pack_edges, relation_supervision
from scripts.train_relational_rollout import CA


def test_proposals_are_legal_invariant_and_ignore_padding():
    n = 7
    idx = torch.arange(n).expand(1,-1)
    elem = torch.ones(1,n,dtype=torch.long)
    elem[:, -1] = -1
    names = torch.full_like(elem,CA)
    role = torch.tensor([[1,0,0,0,2,1,2]])
    ref = torch.arange(n).float().reshape(1,n,1).expand(-1,-1,3) * .08
    xyz = ref[:,None].repeat(1,3,1,1)
    xyz[:,1:,4,1] += .03
    graph = contact_proposals(xyz,elem,idx,role,ref,names)
    moved = contact_proposals(-xyz+5,elem,idx,role,-ref+7,names)
    torch.testing.assert_close(graph.features,moved.features,atol=1.e-6,rtol=1.e-6)
    assert graph.atoms[graph.valid].tolist() == [[0,4],[0,5],[1,5]]
    with_future = torch.cat((xyz,xyz[:, :1]),dim=1)
    import pytest
    with pytest.raises(ValueError,match="three"):
        contact_proposals(with_future,elem,idx,role,ref,names)


def test_relation_teacher_enforces_query_roles_for_native_edge_targets():
    atom = torch.tensor([[[0,4],[1,5],[2,6],[0,5]]]*3)
    left = torch.tensor([[1,1,1,1]]*3)
    right = torch.tensor([[2,1,2,2]]*3)
    d = torch.tensor([[.55,.63,.85,.71]]*3)
    valid = torch.tensor([[1,1,1,0]]*3,dtype=torch.bool)
    operate,keep = relation_supervision(torch.tensor([1,6,4]),d,left,right,valid)
    assert operate.tolist()==[True,True,False]
    assert keep.tolist()==[[True,True,False,False],[True,False,False,False],[False]*4]


def test_edge_packing_retains_both_ends_and_falls_back_when_gate_is_off():
    base = torch.tensor([[[0,1,2,3],[1,2,3,4]]]*2)
    atoms = torch.tensor([[[7,8],[9,10],[7,10]]]*2)
    scores = torch.tensor([[2.,1.5,-1.]]*2)
    packed = pack_edges(base,atoms,scores,torch.tensor([True,False]),11,.6)
    assert packed.shape==base.shape
    assert set(packed[0,0,:2].tolist())=={7,8}
    assert set(packed[0,1,:2].tolist())=={9,10}
    torch.testing.assert_close(packed[1],base[1])
    assert len(set(packed[0,0].tolist()))==4


def test_sparse_project_can_keep_routing_batch_and_encode_in_registered_chunks():
    from prism.regime_rollout import RegimeRollout
    from prism.relational_rollout import RelationalProjection
    from prism.sparse_anchors import AnchorGeometry, SparseAnchorForecaster

    g=torch.Generator().manual_seed(89)
    xyz=torch.rand(3,3,8,3,generator=g)
    elem=torch.ones(3,8,dtype=torch.long)
    resid=torch.arange(8).expand_as(elem)
    role=torch.ones_like(elem)
    task=torch.tensor([1,3,6])
    ref=xyz[:,0]
    model=SparseAnchorForecaster(RelationalProjection(8,2),AnchorGeometry(8),
        RegimeRollout(8),torch.zeros(6),torch.ones(6),2).eval()
    calls=[]
    hook=model.geometry.register_forward_pre_hook(lambda module,args: calls.append(len(args[0])))
    z,idx=model.project(xyz,elem,resid,role,task,ref,elem,geometry_batch=2)
    hook.remove()
    assert calls==[2,1]
    full,whole=model.project(xyz,elem,resid,role,task,ref,elem)
    torch.testing.assert_close(idx,whole)
    torch.testing.assert_close(z,full)
