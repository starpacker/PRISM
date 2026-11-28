import numpy as np
import pytest
from scipy.optimize import approx_fprime
from scipy.special import expit

from prism.v2.passage_training import hard_passage_probabilities, paired_passage_brier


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
