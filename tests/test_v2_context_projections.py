import numpy as np

from prism.v2.context_projections import fit_linear_context


def test_missing_candidate_uses_its_training_mean_in_the_latent():
    rng = np.random.default_rng(61)
    a = rng.normal(size=(100, 2)) + [2.0, 4.0]
    b = rng.normal(size=(200, 1)) - 0.4

    fitted = fit_linear_context([(("a", "b"), a), (("b",), b)], lag=4)

    np.testing.assert_allclose(fitted.mean, [a[:, 0].mean(), np.r_[a[:, 1], b[:, 0]].mean()])
    assert fitted.training_lag_pairs == 292
    x = np.array([[9.0], [1.0]])
    at_mean = np.column_stack((np.full(len(x), fitted.mean[0]), x[:, 0]))
    np.testing.assert_array_equal(fitted.project(("b",), x), fitted.project(("a", "b"), at_mean))
    np.testing.assert_array_equal(fitted.project(("b", "a"), at_mean[:, ::-1]), fitted.project(("b",), x))


def test_tica_and_vamp_pick_the_slower_known_coordinate():
    rng = np.random.default_rng(62)
    x = rng.normal(size=(6000, 2))
    for i in range(1, len(x)):
        x[i, 0] += 0.99 * x[i - 1, 0]
    fitted = fit_linear_context([(("slow", "fast"), x)], lag=10)

    slow = fitted.names.index("slow")
    for method in ("tica", "vamp"):
        direction = fitted.directions[method]
        assert direction[slow] > 10 * abs(direction[1 - slow])
    projected = fitted.project(("slow", "fast"), x[:5])
    assert projected.shape == (5, 3)
    assert np.isfinite(projected).all()
