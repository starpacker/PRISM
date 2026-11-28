import numpy as np
import pytest
from scipy.optimize import approx_fprime

from prism.v2.dynamics import TokenDynamics
from prism.v2.streaming_memory import StreamingMemory


def _base():
    transition = TokenDynamics(2, np.array([0.4]), np.array([1.2]),
                               np.array([[0.20], [0.55], [0.07]]), np.array([[0.24]]))
    return StreamingMemory(transition, 4, 0.7)


def test_zero_noise_coefficients_replay_exactly_and_other_scales_use_only_generated_state():
    from prism.v2.state_dependent_noise import StateNoiseMemory

    rng = np.random.default_rng(55)
    base = _base()
    history = rng.normal(size=(5, 4, 1))
    noise = rng.normal(size=(5, 7, 6, 1))
    neutral = StateNoiseMemory(base, np.zeros(3))
    np.testing.assert_array_equal(neutral.generate_batch(history, noise), base.generate_batch(history, noise))

    coefficients = np.array([0.1, 0.35, -0.25])
    model = StateNoiseMemory(base, coefficients)
    generated = model.generate_batch(history, noise)
    memory = np.broadcast_to(history[:, 0], (len(history), 7)).copy()
    for observed in history[:, 1:-1, 0].T:
        memory = base.decay * memory + (1 - base.decay) * observed[:, None]
    current = np.broadcast_to(history[:, -1], memory.shape).copy()
    transition = base.transition
    expected = []
    for step in range(noise.shape[2]):
        m = (memory - transition.mean[0]) / transition.scale[0]
        x = (current - transition.mean[0]) / transition.scale[0]
        logits = coefficients[0] + coefficients[1] * np.tanh(x) + coefficients[2] * np.tanh(x - m)
        scale = np.exp(np.log(4) * np.tanh(logits))
        z = 0.20 * m + 0.55 * x + 0.07 + 0.24 * noise[:, :, step, 0] * scale
        following = transition.mean[0] + transition.scale[0] * z
        expected.append(following)
        memory, current = base.decay * memory + (1 - base.decay) * current, following
    np.testing.assert_allclose(generated[..., 0], np.stack(expected, axis=-1), atol=1e-14)
    assert model.cached_scalars == base.cached_scalars == 2
    with pytest.raises(ValueError, match="history"):
        model.generate_batch(history[:, :-1], noise)


def test_multistep_scale_gradient_accounts_for_feedback_through_the_noise():
    from prism.v2.state_dependent_noise import _crps_and_gradient

    rng = np.random.default_rng(56)
    initial = rng.normal(size=(6, 2))
    targets = rng.normal(size=(6, 3))
    noise = rng.normal(size=(6, 6, 8))
    parameters = np.array([0.15, -0.8, 0.4])

    def objective(candidate):
        return _crps_and_gradient(candidate, _base(), initial, targets, noise, (1, 3, 6))

    value, gradient = objective(parameters)
    assert value > 0
    numeric = approx_fprime(parameters, lambda x: objective(x)[0], 1e-7)
    np.testing.assert_allclose(gradient, numeric, atol=3e-7, rtol=2e-6)


def test_fit_compares_state_scale_with_a_refit_constant_on_the_same_training_paths():
    from prism.v2.state_dependent_noise import StateNoiseMemory, fit_state_noise

    base = _base()
    rng = np.random.default_rng(57)
    histories = rng.normal(size=(180, 4, 1))
    teacher = StateNoiseMemory(base, np.array([0.15, 1.6, 0.4]))
    future = teacher.generate_batch(histories, rng.normal(size=(180, 1, 7, 1)))[:, 0]
    models, diagnostics = fit_state_noise(base, histories, future, leads=(1, 4, 7),
                                          pairs=8, seed=60, maxiter=50)
    assert diagnostics["constant"]["crps"] > diagnostics["conditional"]["crps"] + 0.015
    np.testing.assert_array_equal(models["constant"].coefficients[1:], [0., 0.])
    assert models["conditional"].base is models["constant"].base is base
    assert np.isfinite(models["conditional"].coefficients).all()
    assert diagnostics["training"]["n_windows"] == len(histories)
