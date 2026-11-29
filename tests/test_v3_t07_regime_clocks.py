import numpy as np

from prism.v3.t07_regime_clocks import RegimeCounts, fit_regime_counts, regime_age


def test_regime_clocks_increment_across_changes_inside_their_own_support():
    count = np.array([[0, 1, 2, 3], [0, 1, 3, 4], [1, 1, 1, 0]])
    np.testing.assert_array_equal(regime_age(count, 9, "band"), [1, 2, 1])
    np.testing.assert_array_equal(regime_age(count, 9, "zero"), [3, 3, 1])


def test_clocks_do_not_read_unobserved_history_and_keep_additive_support():
    n, cap = 9, 4
    total = np.tile([0, 1, 1, 2, 3, 5, 4, 3, 2, 1], 18)
    local = total//2
    model = RegimeCounts(fit_regime_counts([(total, local, n, cap)], spatial=True, clock="band"))
    noise = np.random.default_rng(7).random((1, 12, 16, 2))
    path, g = model.generate(total[:3][None], local[:3][None], n, cap, noise)
    assert np.all(g <= cap) and np.all((path.astype(int)-g >= 0) & (path.astype(int)-g <= n-cap))
    a, b = model.generate(total[:3][None], local[:3][None], n, cap, noise[:, :, :5])
    np.testing.assert_array_equal(a, path[:, :, :5])
    np.testing.assert_array_equal(b, g[:, :, :5])
