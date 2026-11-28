import numpy as np
import pytest
from scipy.optimize import approx_fprime

from prism.v2.dynamics import TokenDynamics
from prism.v2.streaming_memory import StreamingMemory


def base_memory():
    return StreamingMemory(TokenDynamics(2, np.array([0.4]), np.array([1.2]),
        np.array([[0.2], [0.55], [0.07]]), np.array([[0.24]])), observed_frames=4, decay=0.7)


def test_residual_drift_uses_generated_states_and_preserves_the_two_scalar_budget():
    from prism.v2.residual_drift import ResidualDriftMemory

    base = base_memory()
    rng = np.random.default_rng(27)
    history = rng.normal(size=(4, 4, 1))
    noise = rng.normal(size=(4, 5, 3, 1))
    frozen = base.generate_batch(history, noise)
    neutral = ResidualDriftMemory(base, np.zeros(3), nonlinear=True)
    np.testing.assert_array_equal(neutral.generate_batch(history, noise), frozen)
    assert neutral.cached_scalars == base.cached_scalars == 2

    coefficients = np.array([.01, -.08, .05])
    model = ResidualDriftMemory(base, coefficients, nonlinear=True)
    summaries = base.decay * (base.decay * history[:, 0, 0] + (1 - base.decay) * history[:, 1, 0])
    summaries += (1 - base.decay) * history[:, 2, 0]
    memory = np.broadcast_to(summaries[:, None], noise.shape[:2]).copy()
    current = np.broadcast_to(history[:, -1], noise.shape[:2]).copy()
    mean, scale = base.transition.mean[0], base.transition.scale[0]
    expected = []
    for step in range(noise.shape[2]):
        m, x = (memory - mean) / scale, (current - mean) / scale
        mean_update = .20 * m + .55 * x + .07 + .01 - .08 * np.tanh(x) + .05 * np.tanh(x - m)
        next_state = mean + scale * (mean_update + .24 * noise[:, :, step, 0])
        expected.append(next_state)
        memory, current = base.decay * memory + (1 - base.decay) * current, next_state
    np.testing.assert_allclose(model.generate_batch(history, noise)[..., 0], np.stack(expected, axis=-1), atol=1e-14)
    with pytest.raises(ValueError, match="stable"):
        ResidualDriftMemory(base, [0., .5, 0.], nonlinear=False)


@pytest.mark.parametrize("nonlinear", [False, True])
def test_free_rollout_drift_gradient_matches_finite_differences(nonlinear):
    from prism.v2.residual_drift import _score_and_gradient

    rng = np.random.default_rng(28)
    initial = rng.normal(size=(5, 2))
    truth = rng.normal(size=(5, 3))
    noise = rng.normal(size=(6, 5, 8))
    parameters = np.array([0.018, -0.11, .21])

    def objective(p):
        return _score_and_gradient(p, base_memory(), initial, truth, noise, (1, 3, 6), nonlinear=nonlinear)

    score, gradient = objective(parameters)
    assert score > 0
    np.testing.assert_allclose(gradient, approx_fprime(parameters, lambda p: objective(p)[0], 1e-7), atol=3e-7)


def test_fit_refines_matched_linear_and_nonlinear_drifts_with_the_same_innovations():
    from prism.v2.residual_drift import ResidualDriftMemory, fit_residual_drifts

    base = base_memory()
    rng = np.random.default_rng(29)
    observed = rng.normal(size=(180, 4, 1))
    teacher = ResidualDriftMemory(base, [0.05, -0.17, 0.15], nonlinear=True)
    future = teacher.generate_batch(observed, rng.normal(size=(len(observed), 1, 7, 1)))[:, 0]
    arms, info = fit_residual_drifts(base, observed, future, leads=(1, 4, 7),
                                    pairs=6, seed=31, maxiter=40)
    assert info["linear"]["crps"] < info["initial_crps"]
    assert info["nonlinear"]["crps"] < info["initial_crps"]
    assert 0. < info["linear"]["linear_part_spectral_radius"] < 1.
    assert all(arm.base is base and len(arm.coefficients) == 3 for arm in arms.values())
    assert info["training"]["n_windows"] == len(observed)
