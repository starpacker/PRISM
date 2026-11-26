import numpy as np
import torch
from types import SimpleNamespace

from scripts.run_atom_alignment import batch, score


def test_observation_is_only_last_three_frames():
    xyz = np.arange(18*2*3,dtype=np.float32).reshape(18,2,3)
    trace = SimpleNamespace(xyz=xyz, elem=np.array([1,2]),resid=np.array([0,1]),temp=413)
    query = SimpleNamespace(task=3,mask=np.array([0,1]))
    inp = batch([(trace,query,4,0.)], "cpu")
    assert inp[0].shape == (1,3,2,3)
    torch.testing.assert_close(inp[0][0], torch.from_numpy(xyz[2:5]))


def test_crps_brier():
    y = np.array([1.,1.])
    np.testing.assert_allclose(score(np.array([[0.,2.],[0.5,0.5]]),y,np.array([0,3])),[0.5,.25])
