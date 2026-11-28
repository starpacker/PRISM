import numpy as np

from prism.v3.coupled_phase import (
    auxiliary_design, auxiliary_step, fit_auxiliary, fit_target, target_design,
    target_probabilities,
)


def test_auxiliary_model_learns_feedback_on_a_physical_coordinate():
    target = np.deg2rad(np.tile([[-60., -60., -60.], [60., 60., 60.]], (100, 1)))
    current = np.full(len(target), .5)
    next_value = np.where(target[:, -1] < 0, .4, .65)
    model = fit_auxiliary("distance", current, next_value, .5, target)
    driven, noise_free = auxiliary_step("distance", model, [.5, .5], .5, target[:2], [0., 0.])
    disconnected, _ = auxiliary_step("distance", model, [.5, .5], .5, target[:2], [0., 0.], messages=False)
    np.testing.assert_allclose(driven, [.4, .65], atol=.01)
    np.testing.assert_allclose(disconnected[0], disconnected[1])
    assert np.all(driven > 0.)
    assert np.all(noise_free != 0.)


def test_target_message_changes_hazard_with_same_h3_and_base_distribution():
    history = np.broadcast_to(np.deg2rad([-60., -60., -60.]), (200, 3))
    values = np.tile([.4, .7], 100)
    core = np.tile([0, 1], 100)
    phase = np.zeros(len(history))
    base = np.tile([.49, .49, .01, .01], (len(history), 1))
    influence = target_design(history, phase, "distance", values, .55)
    model = fit_target(influence, base, core)
    driven = target_probabilities(model, base[:2], influence[:2])
    off = target_design(history[:2], phase[:2], "distance", values[:2], .55, messages=False)
    disconnected = target_probabilities(model, base[:2], off)
    assert driven[0, 0] > driven[1, 0] + .25
    np.testing.assert_allclose(disconnected[0], disconnected[1])
    np.testing.assert_allclose(driven.sum(axis=1), 1.)


def test_h4_only_comparison_can_use_the_oldest_retained_sample():
    histories = np.deg2rad([[-60., -60., -60., -60.], [60., -60., -60., -60.]])
    matrix = target_design(histories, [0, 0])
    assert np.any(matrix[0] != matrix[1])
    own, msg = auxiliary_design("torsion", [np.pi, -np.pi], 0., histories[:, 1:])
    np.testing.assert_allclose(own[0], own[1], atol=1e-12)
    np.testing.assert_allclose(msg[0], msg[1], atol=1e-12)
