import numpy as np
import pytest
from scipy.optimize import approx_fprime
from scipy.special import expit

from prism.v2.passage_training import hard_passage_probabilities, paired_passage_brier


def test_passage_refinement_accepts_uniform_weights_for_the_registered_onset_grid():
    from prism.v2.passage_training import refine_passage_model
    from prism.v2.streaming_memory import StreamingMemory

    rng = np.random.default_rng(20)
    history = rng.normal(scale=.1, size=(20, 5, 1))
    future = .8 * history[:, -1:] + rng.normal(scale=.03, size=(20, 6, 1))
    base = StreamingMemory.fit(history, future, half_life_ns=1., stride_ns=.1)
    _, trace = refine_passage_model(base, history, future, np.full(20, 7), np.ones(20), log_threshold=0.,
        path_leads=(1, 6), event_leads=(2, 3, 4, 5, 6), event_lead_weights=np.ones(5),
        temperature=.01, event_weight=1., pairs=2, seed=6, maxiter=2)
    np.testing.assert_array_equal(trace["lead_weights"], [0.2] * 5)


def test_hard_passage_needs_a_completed_strict_dwell_at_each_deadline():
    paths = np.array([[[0.9, 1.2, 1.3, 0.8], [0.9, 1.0, 1.2, 1.3], [1.2, 0.9, 1.2, 0.9]]])
    forecast = hard_passage_probabilities(paths, threshold=1.0, direction="above", dwell=2, leads=(2, 3, 4))
    np.testing.assert_allclose(forecast, [[0.0, 1 / 3, 2 / 3]])
    np.testing.assert_allclose(hard_passage_probabilities(2 - paths, threshold=1.0, direction="below",
                                                        dwell=2, leads=(2, 3, 4)), forecast)


def test_training_pairs_use_separate_probability_estimates_and_a_completed_dwell():
    innovations = np.array([[[1.0, 2.0]], [[1.0, -3.0]]])
    initial = np.zeros((1, 2))
    theta = np.zeros(4)

    score, _ = paired_passage_brier(theta, initial, [1], 0., [[0]], innovations, decay=0.9,
                                     leads=(2,), temperature=1., row_weights=[1.], lead_weights=[1.])

    assert score == pytest.approx(expit(1.) * expit(-3.))


def test_passage_sensitivities_match_numeric_free_rollout_gradient():
    rng = np.random.default_rng(64)
    initial = rng.normal(size=(3, 2))
    innovations = rng.normal(size=(5, 3, 12))
    theta = np.array([0.18, 0.65, -0.07, -1.1])

    def objective(parameters):
        return paired_passage_brier(parameters, initial, [1, -1, 1], 0.1, [[0, 0], [0, 1], [1, 1]],
                                   innovations, decay=0.9, leads=(2, 5), temperature=0.15,
                                   row_weights=[0.25, 0.5, 0.25], lead_weights=[0.3, 0.7])

    _, analytic = objective(theta)
    np.testing.assert_allclose(analytic, approx_fprime(theta, lambda x: objective(x)[0], 1e-7), atol=2e-7)


def test_memory_probe_reads_the_exact_two_scalar_generator_state():
    from prism.v2.streaming_memory import _encode
    from scripts.v2_benchmark_atlas_contact_memory_probe import memory_features

    history = np.array([[[1.0], [5.0], [3.0]], [[4.0], [2.0], [0.0]]])
    features = memory_features(history, 0.5)

    np.testing.assert_array_equal(features["hgb_ema2"], _encode(history, (0.5,))[:, :, 0])
    np.testing.assert_array_equal(features["hgb_velocity2"], [[3.0, -2.0], [0.0, -2.0]])
    np.testing.assert_allclose(features["hgb_ema_rms3"][:, -1], [np.sqrt(10), 2.0])
    np.testing.assert_array_equal(features["direct_hgb"], history[:, :, 0])


def test_passage_transfer_matches_the_raw_target_correction_and_keeps_auxiliary_equations():
    from prism.v2.dynamics import TokenDynamics
    from prism.v2.passage_training import transfer_scalar_refinement
    from prism.v2.streaming_memory import StreamingMemory

    def scalar(coef, noise):
        return StreamingMemory(TokenDynamics(2, np.array([1.]), np.array([2.]),
                                             np.asarray(coef)[:, None], np.array([[noise]])), 5, 0.9)

    base = scalar([0.2, 0.6, -0.01], .2)
    refined = scalar([0.15, 0.65, .05], .15)
    transition = TokenDynamics(2, np.array([-.3, .4]), np.array([4., 3.]),
                               np.array([[.25, .1], [.02, .2], [.48, .15], [.01, .31], [.04, .05]]),
                               np.array([[.4, 0.], [.1, .5]]))
    augmented = StreamingMemory(transition, 5, 0.9)

    result = transfer_scalar_refinement(base, refined, augmented)

    raw = np.array([-.1, .23])
    z_base = (raw - base.transition.mean[0]) / base.transition.scale[0]
    z_aug = (raw - transition.mean[0]) / transition.scale[0]
    target_delta = (refined.transition.coef - base.transition.coef)[:, 0]
    aug_delta = (result.transition.coef - transition.coef)[[0, 2, 4], 0]
    np.testing.assert_allclose(transition.scale[0] * (np.r_[z_aug, 1] @ aug_delta),
                               base.transition.scale[0] * (np.r_[z_base, 1] @ target_delta))
    np.testing.assert_array_equal(result.transition.coef[:, 1], transition.coef[:, 1])
    np.testing.assert_array_equal(result.transition.coef[[1, 3], 0], transition.coef[[1, 3], 0])
    np.testing.assert_allclose(result.transition.noise[0], transition.noise[0] * .75)
    np.testing.assert_array_equal(result.transition.noise[1], transition.noise[1])


def test_passage_correction_interpolates_drift_and_geometric_noise_in_the_same_units():
    from dataclasses import replace
    from prism.v2.dynamics import TokenDynamics
    from prism.v2.passage_training import mix_scalar_refinement
    from prism.v2.streaming_memory import StreamingMemory

    base = StreamingMemory(TokenDynamics(2, np.zeros(1), np.ones(1), np.array([[.1], [.4], [.0]]),
                                          np.array([[-.25]])), 5, .8)
    tuned = replace(base, transition=replace(base.transition, coef=np.array([[.2], [.6], [.1]]),
                                            noise=np.array([[-1.]])))
    model = mix_scalar_refinement(base, tuned, .5)
    np.testing.assert_allclose(model.transition.coef[:, 0], [.15, .5, .05])
    np.testing.assert_allclose(model.transition.noise, [[-.5]])


def test_rolling_volatility_updates_after_each_generated_increment():
    from prism.v2.dynamics import TokenDynamics
    from prism.v2.state_dependent_noise import LOG_SCALE_LIMIT
    from prism.v2.streaming_memory import StreamingMemory
    from prism.v2.volatility_memory import VolatilityMemory

    transition = TokenDynamics(2, np.array([0.]), np.array([1.]), np.array([[0.], [.5], [0.]]), np.array([[.25]]))
    base = StreamingMemory(transition, 3, 0.5)
    history = np.array([[[0.], [1.], [2.]]])
    innovations = np.ones((1, 1, 2, 1))
    prefix = VolatilityMemory(base, (0., .4), reference_power=1., rolling=False)
    rolling = VolatilityMemory(base, (0., .4), reference_power=1., rolling=True)

    a = prefix.generate_batch(history, innovations)[0, 0, :, 0]
    b = rolling.generate_batch(history, innovations)[0, 0, :, 0]

    assert prefix.cached_scalars == rolling.cached_scalars == 3
    assert a[0] == b[0] == 1.25
    power = .5 * 1. + .5 * (1.25 - 2.)**2
    expected = .5 * 1.25 + .25 * np.exp(LOG_SCALE_LIMIT * np.tanh(.4 * ((power - 1.) / (power + 1.))))
    assert b[1] == pytest.approx(expected)
    assert a[1] == .5 * 1.25 + .25


def test_coupled_volatility_rescales_only_the_target_innovation_after_unit_conversion():
    from prism.v2.dynamics import TokenDynamics
    from prism.v2.state_dependent_noise import LOG_SCALE_LIMIT
    from prism.v2.streaming_memory import StreamingMemory, _encode
    from prism.v2.volatility_memory import VolatilityMemory

    source = StreamingMemory(TokenDynamics(2, np.array([2.]), np.array([3.]),
        np.array([[.1], [.5], [0.]]), np.array([[.2]])), 3, .5)
    transition = TokenDynamics(2, np.array([4., -1.]), np.array([2., 5.]),
        np.array([[.12, .03], [0., .08], [.40, .06], [.04, .52], [.02, -.01]]),
        np.array([[.25, .11], [.18, .32]]))
    coupled = StreamingMemory(transition, 3, .5)
    history = np.array([[[3., -2.], [3.5, 1.], [5.5, 2.]]])
    draws = np.array([[[[.70, -.35], [-.83, .92]]]])
    model = VolatilityMemory(source, (.1, .4), reference_power=.25, rolling=True).transfer_to(coupled)

    prefix = (history - transition.mean) / transition.scale
    memory, current = _encode(prefix, (.5,))[0]
    power = np.diff(prefix[0, :, 0]).dot(np.diff(prefix[0, :, 0])) / 2
    reference = .25 * (3. / 2.)**2
    expected = []
    for normal in draws[0, 0]:
        innovation = transition.noise @ normal
        activity = (power - reference) / (power + reference)
        innovation[0] *= np.exp(LOG_SCALE_LIMIT * np.tanh(.1 + .4 * activity))
        following = np.r_[memory, current, 1.] @ transition.coef + innovation
        expected.append(following * transition.scale + transition.mean)
        power = .5 * power + .5 * (following[0] - current[0])**2
        memory, current = .5 * (memory + current), following

    assert model.cached_scalars == 5
    assert model.reference_power == reference
    np.testing.assert_allclose(model.generate_batch(history, draws)[0, 0], expected, rtol=0., atol=1e-14)


def test_volatility_fit_can_use_path_crps_without_event_labels():
    from prism.v2.dynamics import TokenDynamics
    from prism.v2.streaming_memory import StreamingMemory
    from prism.v2.volatility_memory import fit_volatility_noise

    transition = TokenDynamics(2, np.array([0.]), np.array([1.]), np.array([[.1], [.5], [0.]]), np.array([[.3]]))
    base = StreamingMemory(transition, 3, .5)
    rng = np.random.default_rng(1023)
    history = rng.normal(size=(8, 3, 1))
    future = base.generate_batch(history, rng.normal(size=(8, 1, 4, 1)))[:, 0]

    models, trace = fit_volatility_noise(base, history, future, path_leads=(1, 4), pairs=4, seed=20, maxiter=8)

    assert trace["initial_soft_brier"] is None
    assert trace["event_multiplier"] == 0
    assert trace["rolling_volatility"]["final_soft_brier"] is None
    assert trace["rolling_volatility"]["final_log_crps"] <= trace["refit_constant"]["final_log_crps"] + 1e-12
    assert models["rolling_volatility"].cached_scalars == 3


def test_t07_soft_boundary_corresponds_to_original_count_labels():
    from scripts.v2_benchmark_mdcath_t07 import THRESHOLD
    from scripts.v2_benchmark_mdcath_t07_controls import encode_loss
    from scripts.v2_benchmark_mdcath_t07_volatility import soft_count_boundary

    for size in range(3, 37):
        fraction = np.arange(size + 1) / size
        encoded = encode_loss(fraction, size)
        np.testing.assert_array_equal(encoded > soft_count_boundary(size), fraction >= THRESHOLD)
