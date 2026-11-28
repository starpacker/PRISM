import numpy as np
import pytest

from prism.v3.t03_critics import (
    fit_var, forecast_cdf, path_summary, predict_var, representation_features,
    scored_cdf, specialist_paths,
)


def test_var_free_paths_keep_torsion_on_circular_support():
    trajectory = np.linspace(np.pi - .2, np.pi + .2, 30)
    model = fit_var("torsion", [(trajectory, np.pi)], 1)
    history = trajectory[:3]
    noise = np.zeros((2, 4, 2))
    actual = predict_var("torsion", model, history, np.pi, noise)
    assert actual.shape == (2, 4)
    assert np.all((-np.pi <= actual) & (actual < np.pi))
    np.testing.assert_allclose(actual[0], actual[1])
    assert np.max(np.abs(np.angle(np.exp(1j * (actual - history[-1]))))) < .2


def test_specialist_reaches_only_chart_support():
    transition = np.broadcast_to([0., 1.], (3, 2, 2))
    model = {"edges": [-1, 0, 1], "cdf": transition}
    draws = np.array([[[.5, .25], [.5, .75]]])
    result = specialist_paths("soft_contact", model, [.3, .4, .5], .5, draws)
    np.testing.assert_allclose(result, [[.5621765008857981, .679178699175393]])


def test_representation_depends_on_third_retained_sample():
    a = representation_features("torsion", np.array([.2, .4, .5]), .3, .1, 1)
    b = representation_features("torsion", np.array([.4, .4, .5]), .3, .1, 1)
    assert np.any(a != b)
    with pytest.raises(ValueError, match="three"):
        representation_features("torsion", np.array([.1, .2, .4, .5]), .3, .1, 1)


def test_brier_uses_same_49_onset_leads_for_each_seed():
    perfect = np.r_[0., np.ones(48)]
    never = np.zeros(49)
    np.testing.assert_allclose(scored_cdf([perfect, never], 2), [0., 48 / 49])
    np.testing.assert_equal(scored_cdf([never], None), [0.])
    with pytest.raises(ValueError, match="CDF"):
        scored_cdf([np.r_[1., never[1:]]], None)


def test_task_readout_requires_two_future_core_samples():
    trajectories = np.deg2rad([[-60, 60, -60, 60, 60], [-60, 60, -60, -60, -60]])
    assert forecast_cdf(trajectories, 0).tolist() == [0., 0., 0., .5]
    assert path_summary(trajectories)["core_transition_fraction"] == .625
