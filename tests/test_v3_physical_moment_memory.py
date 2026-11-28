import numpy as np
import pytest

from prism.v3.physical_moment_memory import init_moments, update_moments


def test_causal_moment_initialization_can_be_split_at_any_observation():
    values = np.array([[0., 1., 3., 2.], [4., 3., 4., 5.]])
    dt = .1
    times = (.1, .4)
    state = init_moments(values[:, :2], dt, times)
    for j in (2, 3):
        state = update_moments(state, values[:, j], dt, times)
    np.testing.assert_array_equal(state, init_moments(values, dt, times))


def test_weighted_variance_and_short_memory_on_one_half_life():
    state = init_moments(np.array([[2., 4.]]), 1., (1., 1.))
    np.testing.assert_array_equal(state, [[3., 3., 1.]])


def test_cannot_initialize_without_a_legal_observation():
    with pytest.raises(ValueError, match="observation"):
        init_moments(np.empty((2, 0)), .1, (.2, .8))
