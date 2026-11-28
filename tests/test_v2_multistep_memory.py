from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import norm

from prism.v2.dynamics import TokenDynamics
from prism.v2.streaming_memory import StreamingMemory


def _model(a=0.1, b=0.15, intercept=0.05, sigma=0.55):
    transition = TokenDynamics(2, np.array([0.8]), np.array([1.7]),
                               np.array([[a], [b], [intercept]]), np.array([[sigma]]))
    return StreamingMemory(transition, observed_frames=3, decay=0.6)


def _gaussian_crps(mean, sigma, truth):
    z = (truth - mean) / sigma
    return sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def test_training_objective_matches_two_free_marginals_in_physical_units():
    from prism.v2.multistep_memory import refine_streaming

    history = np.array([[1.2, 0.7, 1.5], [0.2, 0.5, 0.8]])[:, :, None]
    targets = np.array([[1.3, 0.5], [0.9, 0.6]])[:, :, None]
    model = _model(a=0.2, b=0.4, intercept=-0.1, sigma=0.3)
    _, diagnostic = refine_streaming(model, history, targets, leads=(1, 2), maxiter=2)

    standardized = (history[:, :, 0] - 0.8) / 1.7
    first_summary = 0.6 * standardized[:, 0] + 0.4 * standardized[:, 1]
    first_mean = 0.2 * first_summary + 0.4 * standardized[:, 2] - 0.1
    next_summary = 0.6 * first_summary + 0.4 * standardized[:, 2]
    second_mean = 0.2 * next_summary + 0.4 * first_mean - 0.1
    means = 0.8 + 1.7 * np.column_stack((first_mean, second_mean))
    # The summary does not yet include the first generated value at lead 2.
    sigma = 1.7 * 0.3 * np.array([1., np.sqrt(1. + 0.4**2)])
    expected = _gaussian_crps(means, sigma, targets[:, :, 0]).mean()
    assert diagnostic["initial_crps"] == pytest.approx(expected, abs=1e-13)


def test_refinement_reduces_training_crps_and_preserves_rollout_contract():
    from prism.v2.multistep_memory import refine_streaming

    histories = np.random.default_rng(13).normal(0.8, 1.3, size=(72, 3, 1))
    teacher = _model(a=0.3, b=0.55, intercept=0.1, sigma=0.12)
    future = np.stack([teacher.generate(initial, 5, 1, seed=i)[0]
                       for i, initial in enumerate(histories)])
    model = _model()
    refined, info = refine_streaming(model, histories, future, leads=(1, 3, 5), maxiter=60)

    assert info["accepted"]
    assert info["final_crps"] < 0.85 * info["initial_crps"]
    assert 0 < info["spectral_radius"] < 1
    assert info["n_windows"] == len(histories)
    np.testing.assert_array_equal(refined.transition.mean, model.transition.mean)
    np.testing.assert_array_equal(refined.transition.scale, model.transition.scale)
    assert refined.decay == model.decay and refined.observed_frames == model.observed_frames
    assert refined.cached_scalars == model.cached_scalars == 2
    paths = refined.generate(histories[0], 5, 2, seed=40)
    assert paths.shape == (2, 5, 1) and np.isfinite(paths).all()
    np.testing.assert_array_equal(paths, refined.generate(histories[0], 5, 2, seed=40))


def test_unstable_warm_start_cannot_be_returned():
    from prism.v2.multistep_memory import refine_streaming

    histories = np.random.default_rng(20).normal(0.8, 1.3, size=(36, 3, 1))
    teacher = _model(a=0.3, b=0.2, intercept=0.0, sigma=0.1)
    future = np.stack([teacher.generate(initial, 3, 1, seed=i)[0]
                       for i, initial in enumerate(histories)])
    refined, info = refine_streaming(_model(b=1.8), histories, future, leads=(1, 3), maxiter=60)
    assert info["initial_spectral_radius"] > 1
    a, b, _ = refined.transition.coef[:, 0]
    assert max(abs(np.linalg.eigvals([[refined.decay, 1 - refined.decay], [a, b]]))) < 1
    assert info["accepted"]


def test_refinement_rejects_unaligned_or_nonfinite_training_cases():
    from prism.v2.multistep_memory import refine_streaming

    model = _model()
    history = np.ones((3, 3, 1))
    future = np.ones((3, 2, 1))
    with pytest.raises(ValueError, match="lead"):
        refine_streaming(model, history, future, leads=(0, 2), maxiter=4)
    with pytest.raises(ValueError, match="lead"):
        refine_streaming(model, history, future, leads=(1, 1), maxiter=4)
    with pytest.raises(ValueError, match="observed"):
        refine_streaming(model, history[:, 1:], future, leads=(2,), maxiter=4)
    future[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        refine_streaming(model, history, future, leads=(1,), maxiter=4)
    with pytest.raises(ValueError, match="scalar"):
        refine_streaming(replace(model, transition=replace(model.transition, mean=np.zeros(2))),
                         history, np.ones((3, 2, 1)), leads=(1,), maxiter=4)


def _coupled_model():
    transition = TokenDynamics(
        2, np.array([0.8, -0.2]), np.array([1.7, 0.4]),
        np.array([[0.1, 0.03], [-0.05, 0.08], [0.2, 0.15], [0.12, 0.35], [0.01, -0.1]]),
        np.array([[0.55, 0.1], [0.25, 0.3]]),
    )
    return StreamingMemory(transition, observed_frames=3, decay=0.6)


def test_coupled_target_objective_includes_cross_coordinate_process_covariance():
    from prism.v2.multistep_memory import refine_coupled_target

    model = _coupled_model()
    transition = model.transition
    observed = np.random.default_rng(32).normal(size=(5, 3, 2))
    future = np.random.default_rng(80).normal(size=(5, 2))
    _, info = refine_coupled_target(model, observed, future, target=0, leads=(1, 2), maxiter=2)

    z = (observed - transition.mean) / transition.scale
    memory = 0.6 * z[:, 0] + 0.4 * z[:, 1]
    first = memory @ transition.coef[:2] + z[:, 2] @ transition.coef[2:4] + transition.coef[-1]
    memory = 0.6 * memory + 0.4 * z[:, 2]
    second = memory @ transition.coef[:2] + first @ transition.coef[2:4] + transition.coef[-1]
    means = transition.mean[0] + transition.scale[0] * np.column_stack((first[:, 0], second[:, 0]))
    variance = np.sum(transition.noise[0] ** 2)
    at_second_lead = transition.coef[2:4, 0] @ transition.noise
    sigma = transition.scale[0] * np.sqrt([variance, variance + at_second_lead @ at_second_lead])
    assert info["initial_crps"] == pytest.approx(_gaussian_crps(means, sigma, future).mean(), abs=1e-13)


def test_coupled_refinement_preserves_auxiliary_equation_and_state_budget():
    from prism.v2.multistep_memory import refine_coupled_target

    model = _coupled_model()
    coef = model.transition.coef.copy()
    coef[:, 0] = [0.2, 0.1, 0.45, 0.25, 0.1]
    noise = model.transition.noise.copy()
    noise[0] *= 0.2
    teacher = replace(model, transition=replace(model.transition, coef=coef, noise=noise))
    rng = np.random.default_rng(13)
    observed = rng.normal(size=(72, 3, 2))
    innovations = rng.normal(size=(len(observed), 1, 5, 2))
    future = teacher.generate_batch(observed, innovations)[:, 0, :, 0]

    refined, info = refine_coupled_target(model, observed, future, target=0, leads=(1, 3, 5), maxiter=60)

    assert info["accepted"] and info["final_crps"] < 0.8 * info["initial_crps"]
    assert 0 < info["spectral_radius"] < 1
    np.testing.assert_array_equal(refined.transition.coef[:, 1], model.transition.coef[:, 1])
    np.testing.assert_array_equal(refined.transition.noise[1], model.transition.noise[1])
    np.testing.assert_array_equal(refined.transition.mean, model.transition.mean)
    np.testing.assert_array_equal(refined.transition.scale, model.transition.scale)
    assert refined.decay == model.decay and refined.observed_frames == model.observed_frames
    assert refined.cached_scalars == model.cached_scalars == 4
    paths = refined.generate_batch(observed, innovations)
    np.testing.assert_array_equal(paths[:, :, 0, 1], model.generate_batch(observed, innovations)[:, :, 0, 1])
    assert paths.shape == (len(observed), 1, 5, 2) and np.isfinite(paths).all()

    with pytest.raises(ValueError, match="target"):
        refine_coupled_target(model, observed, future, target=2, leads=(1, 3), maxiter=4)
    with pytest.raises(ValueError, match="future"):
        refine_coupled_target(model, observed, future[..., None], target=0, leads=(1, 3), maxiter=4)
