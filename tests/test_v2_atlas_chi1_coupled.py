import numpy as np
import torch

from scripts import v2_train_atlas_chi1_coupled as run


def test_low_temperature_soft_stable_first_entry_matches_frozen_circular_dwell():
    # A one-frame visit followed by the gap cannot trigger an event. Wrapped
    # +pi and -pi are consecutively within the same alternative core.
    theta=np.deg2rad([[-60,60,0,-60,180,-180,-60]])
    paths=torch.tensor(np.stack((np.sin(theta),np.cos(theta)),axis=-1))[:,None]
    actual=run.soft_passage(paths,torch.tensor([0]),.001)[0,0].numpy()
    np.testing.assert_allclose(actual,run.rot.onsets(theta[0],0),atol=1e-7)


def test_r1_schedule_exposes_every_training_cluster_equally_each_update():
    clusters=np.repeat(np.arange(30),220)
    schedule=run.batch_schedule(clusters,313)
    assert schedule.shape==(run.UPDATES,60)
    for row in schedule:
        np.testing.assert_array_equal(np.bincount(clusters[row]),np.full(30,2))
    assert len(np.unique(schedule))==schedule.size


def test_numpy_deployment_matches_differentiable_two_channel_rollout():
    from scripts.v2_evaluate_atlas_chi1_coupled import rollout
    rng=np.random.default_rng(813)
    anchor=dict(mean=[.1,-.2],scale=[.9,.6],coef=[[.2,.05],[-.2,.3],[.75,-.1],[.1,.58],[.11,-.09]],
                noise=[[.3,.08],[-.12,.15]],decay=.91)
    model=run.AngularEMA(anchor)
    weights=rng.normal(size=(2,4,2))*.2
    with torch.no_grad():
        model.weights.copy_(torch.as_tensor(weights))
        x=rng.uniform(-np.pi,np.pi,size=(4,21))
        noise=rng.normal(size=(4,8,50,2))
        xy=model(torch.as_tensor(x),torch.as_tensor(noise)).numpy()
    direct=rollout(anchor,weights,x,noise)
    delta=np.angle(np.exp(1j*(direct-np.arctan2(xy[...,0],xy[...,1]))))
    assert np.abs(delta).max()<1e-12


def test_independent_anchor_prevents_cross_component_feedback():
    rng=np.random.default_rng(219)
    x=rng.uniform(.2,1.,size=(1,21))
    angles=torch.tensor(np.concatenate((x,np.pi-x)))
    z=rng.normal(size=(2,5,50,2))
    z[1,...,0]=z[0,...,0]
    anchor=dict(mean=[.1,-.2],scale=[.9,.6],coef=[[.2,0.],[0.,.3],[.75,0.],[0.,.58],[.11,-.09]],
                noise=[[.3,0.],[0.,.15]],decay=.91)
    weights=torch.tensor(rng.normal(size=(2,4,2))*.2)
    with torch.no_grad():
        isolated=run.AngularEMA(anchor)
        isolated.weights.copy_(weights)
        v=isolated(angles,torch.tensor(z)).numpy()
        np.testing.assert_allclose(v[0,...,0],v[1,...,0],atol=1e-12,rtol=0)
        anchor['coef'][1][0]=.23
        joint=run.AngularEMA(anchor)
        joint.weights.copy_(weights)
        v=joint(angles,torch.tensor(z)).numpy()
        assert np.abs(v[0,...,0]-v[1,...,0]).max()>.1
