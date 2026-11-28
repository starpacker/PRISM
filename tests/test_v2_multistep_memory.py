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
