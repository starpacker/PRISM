import numpy as np

from prism.gaussian import GaussianSystem, conditional_future, covariance_blocks


def test_scalar_ar_exact_forecast_variance_and_history_irrelevance():
    system = GaussianSystem(np.array([[.5]]), np.array([[3.]]))
    for history in (1, 4):
        coefficient, residual = conditional_future(system, np.eye(1), history, np.eye(1), 2)
        np.testing.assert_allclose(coefficient[0, :-1], np.zeros(history - 1), atol=1e-14)
        np.testing.assert_allclose(coefficient[0, -1], .25)
        np.testing.assert_allclose(residual[0, 0], 3.75)


def test_cross_covariance_orientation_for_nonreversible_dynamics():
    system = GaussianSystem(np.array([[.4, .3], [-.2, .1]]), np.eye(2))
    result = covariance_blocks(system, np.eye(2), [1], np.eye(2), [0, 1])
    np.testing.assert_allclose(result, np.column_stack([system.A @ system.stationary, system.stationary]))


def test_full_state_latest_frame_is_sufficient_with_multiple_history_frames():
    system = GaussianSystem(np.array([[.4, .3], [-.2, .1]]), np.eye(2))
    _, short = conditional_future(system, np.eye(2), 1, np.eye(2), [1, 3])
    _, long = conditional_future(system, np.eye(2), 5, np.eye(2), [1, 3])
    np.testing.assert_allclose(short, long, atol=1e-14)
