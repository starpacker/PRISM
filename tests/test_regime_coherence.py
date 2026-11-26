import torch

from prism.regime_coherence import confirmation_cdf, dwell_survival, labeled_paths


def test_labeled_paths_select_only_the_observed_stratified_component():
    x=torch.arange(2*12*17*2.).reshape(2,12,17,2).requires_grad_()
    out=labeled_paths(x,torch.tensor([2,0]))
    torch.testing.assert_close(out[0],x[0,6:9])
    torch.testing.assert_close(out[1],x[1,:3])
    out.sum().backward()
    assert not x.grad[0,:6].any()
    assert x.grad[0,6:9].all()


def test_confirmation_cdf_uses_three_frames_and_excludes_a_b_ties():
    path=torch.full((3,1,17,2),.10)
    path[0,0,5:10,0]=.30
    path[1,0,3:7]=.30
    path[2,0,3:7,0]=.30
    path[2,0,4:8,1]=.30
    path.requires_grad_()
    task=torch.tensor([6,8,8])
    actual=confirmation_cdf(path,task,[4,5,7],.03)
    assert actual[:,0].tolist()==[[0,0,1],[0,0,0],[0,1,1]]
    actual.sum().backward()
    assert path.grad[0].abs().sum()>0


def test_longest_dwell_counts_one_run_and_has_gradient():
    path=torch.full((1,2,17,2),.10)
    path[0,0,2:7,0]=.30
    path[0,1,1:4,0]=.30
    path[0,1,9:12,0]=.30
    path.requires_grad_()
    z=dwell_survival(path,torch.tensor([6]),[3,5,6],.025)
    assert z[0].tolist()==[[1,1,0],[1,0,0]]
    z.sum().backward()
    assert path.grad.abs().sum()>0


def test_confirmation_is_exactly_the_registered_readout_at_each_prefix():
    from prism.mixture_calibration import hard_event

    path=torch.rand(6,7,17,2,generator=torch.Generator().manual_seed(77))
    task=torch.tensor([3,5,6,7,8,9])
    leads=[3,4,7,10,12,16]
    got=confirmation_cdf(path,task,leads,.03)
    expected=torch.stack([hard_event(path[:,:,:t+1],task) for t in leads],dim=-1)
    assert torch.equal(got.bool(),expected)
