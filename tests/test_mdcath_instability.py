import numpy as np
import torch

from prism.instability_data import classify_dssp, event_outcome
from prism.instability_model import InstabilityModel


def test_event_excludes_prevalent_cases_and_requires_three_future_frames():
    value = np.array([[0., .1, .1, .3, .4, .3], [0., .3, .3, .4, .4, .4], [0., 0., 0., .3, .4, .1]])
    eligible, hit = event_outcome(value, 2, 3, .25, 3)
    assert eligible.tolist() == [True, False, True]
    assert hit.tolist() == [True, False, False]


def test_dssp_coalesces_helix_and_strand_subtypes():
    v = np.array([[b'H', b'E', b'T'], [b'G', b'B', b'E'], [b'T', b'E', b'T']])
    loss = classify_dssp(v)
    np.testing.assert_allclose(loss, [0, 0, 0.5])


def test_autonomous_rollout_uses_only_supplied_history():
    torch.manual_seed(11)
    model = InstabilityModel(groups=12, slots=6, mode="conditioned").eval()
    x = torch.randn(2, 3, 12, 10)
    static = torch.randn(2, 12, 4)
    t = torch.tensor([0.1, 0.7])
    q = torch.tensor([0, 3])
    noise = torch.randn(2, 7, 6)
    a, p = model.predict(x, static, t, q, noise)
    b, _ = model.predict(x.clone(), static, t, q, noise)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert a.shape == (2, 7)
    assert p.shape == (2, 12, 6)
