import numpy as np

from prism.v2.streaming_memory import StreamingMemory
from prism.v3 import t11_shape_feedback as feedback


def test_zero_feedback_keeps_every_strong_ema_path_with_generated_shape():
    rng = np.random.default_rng(12)
    rg = 2. + .04 * rng.normal(size=(50, 3, 1))
    future = rg[:, -1:] + .02 * rng.normal(size=(50, 1, 1))
    anchor = StreamingMemory.fit(rg, future, half_life_ns=2., stride_ns=1.)
    side = rng.normal(size=rg.shape)[..., 0]
    static = rng.normal(size=(len(rg), 2))
    model = feedback.fit(anchor, rg[..., 0], side, static, future[:, 0, 0], side[:, -1] + .1, "shape")
    noise = rng.normal(size=(4, 5, 10, 2))
    path, _ = feedback.rollout(anchor, model, rg[:4, :, 0], side[:4], static[:4], noise, "zero")
    expected = anchor.generate_batch(rg[:4], noise[..., :1])[..., 0]
    np.testing.assert_array_equal(path[..., 0], expected)
    assert np.std(path[..., 1]) > 0.


def test_time_state_uses_only_observed_changes_and_updates_from_generated_values():
    rg = np.array([[2., 3., 2.]])
    state = feedback.initialize(rg, None, .5, "time")
    np.testing.assert_array_equal(state, [[2.5, 2., 0., 1.]])
    next_state = feedback.advance(state, np.array([4.]), None, .5, "time")
    np.testing.assert_array_equal(next_state, [[2.25, 4., 1., 2.5]])
