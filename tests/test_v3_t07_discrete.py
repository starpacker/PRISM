import numpy as np

from prism.v3.t07_discrete import DiscreteCounts, fit_counts


def test_constant_native_counts_remain_constant_without_gaussian_boundary_escape():
    q = np.zeros(90, dtype=int)
    model = DiscreteCounts(fit_counts([(q, None, 8, 0)], spatial=False))
    noise = np.random.default_rng(5).random((2, 12, 16, 2))
    y, group = model.generate(np.zeros((2, 3), dtype=int), None, 8, 0, noise)
    assert not y.any() and group is None


def test_transfer_predictions_always_stay_on_exact_additive_support_and_replay():
    t = np.arange(180)
    sub = np.rint(2 + 1.5*np.sin(t/9)).astype(int)
    q = sub + np.rint(3 + 2*np.sin(t/7)).astype(int)
    model = DiscreteCounts(fit_counts([(q, sub, 12, 4)], spatial=True))
    noise = np.random.default_rng(71).random((1, 32, 16, 2))
    a, b = model.generate(q[:3][None], sub[:3][None], 12, 4, noise)
    assert np.all((b <= 4) & (a.astype(int) >= b) & (a.astype(int)-b <= 8))
    c, d = model.generate(q[:3][None], sub[:3][None], 12, 4, noise[:, :, :6])
    np.testing.assert_array_equal(c, a[:, :, :6])
    np.testing.assert_array_equal(d, b[:, :, :6])


def test_exact_observed_sample_move_is_compatible_with_unseen_capacities():
    q = np.repeat([0, 2, 4, 6, 8, 6, 4, 2], 16)
    s = q // 2
    model = DiscreteCounts(fit_counts([(q, s, 8, 4)], spatial=True))
    total, subgroup = model.generate(np.array([[2, 1, 0]]), np.array([[1, 1, 0]]), 3, 1,
                                    np.random.default_rng(1).random((1, 24, 16, 2)))
    assert np.all((total <= 3) & (subgroup <= 1) & (total.astype(int)-subgroup <= 2))
