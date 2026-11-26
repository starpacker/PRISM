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


def test_autonomous_rollout_ignores_replaced_future_frames():
    from dataclasses import replace

    from prism.instability_data import Trace
    from scripts.evaluate_mdcath_instability import forecast

    torch.manual_seed(11)
    model = InstabilityModel(groups=12, slots=6, mode="conditioned").eval()
    rng = np.random.default_rng(5)
    x = rng.normal(size=(12, 12, 10)).astype(np.float32)
    static = rng.normal(size=(12, 4)).astype(np.float32)
    labels = rng.normal(size=(12, 4)).astype(np.float32)
    trace = Trace("fixture", 4, 413, x, static, labels)
    altered = replace(trace, features=x.copy(), labels=labels.copy())
    altered.features[3:] = 25
    altered.labels[3:] = -25
    config = {"horizons_ns":[8], "history_frames":3, "draws":2, "slots":6, "seed":11}
    (a,), (p,), _ = forecast(model, [(trace,2)], 3, config)
    (b,), _, _ = forecast(model, [(altered,2)], 3, config)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (2, 8)
    assert p.shape == (12, 6)


def test_cumulative_incidence_starts_after_minimum_dwell_and_is_monotone():
    from prism.instability_model import cumulative_incidence

    result = cumulative_incidence(torch.zeros((1,5)),3)
    torch.testing.assert_close(result,torch.tensor([[0.,0.,.5,.75,.875]]))
