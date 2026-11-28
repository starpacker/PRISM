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
