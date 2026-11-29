import numpy as np

from prism.v3 import t15_context_dynamics as ctx
from prism.v3 import t15_native_contacts as legacy


def test_neutral_context_replays_original_integer_paths():
    rng = np.random.default_rng(33)
    n = 200
    trace = np.clip(180 + np.cumsum(rng.integers(-8, 5, 120)), 0, n)
    baseline = legacy.fit_time([(trace, n)], 3, [7., 3.], [0, 4, 8])
    history = np.array([[200, 180, 170], [179, 178, 184]])
    noise = rng.normal(size=(2, 6, 16))
    got = ctx.rollout(baseline, None, history, n, np.ones(3), [2, 68], noise, [0., 0.])
    np.testing.assert_array_equal(got, legacy.time_paths(baseline, history, n, noise))


def test_clock_contributes_only_to_declared_context_arms():
    features = np.arange(10).reshape(2, 5)
    static = np.ones((2, 3))
    early, late = [2, 3], [30, 31]
    for role in ['state', 'graph']:
        np.testing.assert_array_equal(ctx.context_design(features, static, early, role),
                                      ctx.context_design(features, static, late, role))
    for role in ['clock', 'joint']:
        assert not np.array_equal(ctx.context_design(features, static, early, role),
                                  ctx.context_design(features, static, late, role))
