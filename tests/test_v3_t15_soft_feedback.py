import numpy as np

from prism.v3 import t15_context_dynamics as ctx, t15_native_contacts as native, t15_soft_feedback as soft


def test_soft_support_respects_the_total_integer_lattice():
    hard = np.array([0, 2, 8, 9, 10])
    lo, hi = soft.bounds(hard, 10, 3)
    np.testing.assert_allclose(lo, [0., 0., 1./6., 1./3., .5])
    np.testing.assert_allclose(hi, [.5, 5./6., 1., 1., 1.])


def test_neutral_soft_feedback_replays_time_and_generates_valid_side():
    rng = np.random.default_rng(85)
    total = np.clip(160 + np.cumsum(rng.integers(-5, 5, 160)), 10, 195)
    graph = np.arange(3) / 3.
    model = native.fit_time([(total, 200)], 3, [7., 3.], [0, 2, 4, 8])
    modifier = ctx.fit(model, [(total, 200, graph)], [0, 2, 4, 8])["joint"]
    values = np.clip(total / 230. + rng.normal(0., .01, len(total)), .01, .99)
    coupled = soft.fit(model, modifier, [(total, values, 200, graph)], [0, 2, 4, 8], "space")
    noise = rng.normal(size=(1, 8, 16, 2))
    prefix, side = total[None, :3], values[None, :3]
    got, peer = soft.rollout(model, modifier, coupled, prefix, side, 200, 50, graph, [2], noise, 0.)
    exact = ctx.rollout(model, modifier, prefix, 200, graph, [2], noise[..., 0], [1., 1.])
    np.testing.assert_array_equal(got, exact)
    lo, hi = soft.bounds(got, 200, 50)
    assert np.all((peer >= lo) & (peer <= hi))
