import numpy as np

from prism.v3 import q3_anchored_bundle as bundle
from prism.v3 import q3_compact_control as compact
from prism.v3 import q3_partition_memory as original


def test_zero_feedback_preserves_compact_control_with_live_second_subgroup():
    rng = np.random.default_rng(841)
    parts = rng.binomial([7, 7, 14], [.4, .3, .2], size=(500, 3))
    total, first, second = parts.sum(1), parts[:, 0], parts[:, 1]
    base = original.fit_partition_memory([(total, first, 28, 7)], width=21, dt=.1, half=(.7, .3))
    model = bundle.fit(base, [(total, first, second, 28, 7)], mode="space", half=.3, recursions=(0,1),
                       ridge=.001, noise_scale=.5)
    observed = (total[None, :21], first[None, :21], second[None, :21])
    counts, means = bundle.initialize(base, *observed, 28, 7, mode="space", half=.3)
    assert counts.dtype == np.uint16 and means.dtype == np.float64
    assert counts[0].nbytes + means[0].nbytes == 30
    noise = rng.standard_normal((1, 8, 50, 3))
    a, b, c = bundle.rollout(base, model, *observed, 28, 7, noise, strength=0.)
    x, y, _ = compact.rollout(base, *observed[:2], 28, 7, noise[..., :2])
    np.testing.assert_array_equal(a, x)
    np.testing.assert_array_equal(b, y)
    assert np.all((c <= 7) & (a.astype(int)-b-c >= 0) & (a.astype(int)-b-c <= 14))


def test_temporal_layout_persists_lag_and_extra_ema():
    total = np.arange(3, 10)[None, :]
    first = np.full_like(total, 2)
    base = dict(dt=.1, half=(.7, .3))
    count, mean = bundle.initialize(base, total, first, None, 16, 4, mode="time", half=1.4)
    np.testing.assert_array_equal(count, [[9, 2, 8]])
    assert mean[0, 2] < 9/16
    assert count[0].nbytes + mean[0].nbytes == 30
