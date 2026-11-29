import numpy as np

from prism.v3 import t07_count_history as kernel


def test_history_records_prior_direction_and_keeps_exact_counts():
    q = np.asarray([[0, 1, 2], [2, 1, 2], [2, 2, 2]])
    counts, mean = kernel.initialize(q, .25)
    np.testing.assert_array_equal(counts, q)
    assert counts.dtype == np.uint16 and mean.dtype == np.float64
    d, recent, earlier = kernel.descriptors(counts, mean)
    assert d.shape == (3,)
    np.testing.assert_array_equal(recent, [3, 3, 2])
    np.testing.assert_array_equal(earlier, [3, 1, 2])


def test_discrete_curves_remain_physical_for_every_history_depth():
    rng = np.random.default_rng(916)
    raw = rng.binomial(7, .42, 300)
    snapshot = kernel.fit([(raw, 7)], width=3, decay=.25, recursions=(0, 1, 4), stay=32., destination=16.)
    model = kernel.CountHistory(snapshot)
    q = raw[:9].reshape(3, 3)
    u = rng.random((3, 5, 16))
    for depth in range(3):
        paths = model.generate(q, 7, u, depth=depth)
        np.testing.assert_array_equal(paths, model.generate(q, 7, u, depth=depth))
        assert paths.shape == u.shape and paths.dtype == np.uint16
        assert np.all(paths <= 7)
