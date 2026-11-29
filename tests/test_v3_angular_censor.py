import numpy as np

from prism.v3.angular_censor import advance, history_features, initialize


def test_unobserved_dwell_start_leaves_a_lower_bound_until_a_physical_transition():
    history = [[1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]]
    state = initialize(history, age_cap=5, decay=.8, signed=True)
    np.testing.assert_array_equal(state[:, 1], [-3., 2.])
    assert state.nbytes == 2*24
    next_state = advance(state, np.array([1.0, -1.0]), age_cap=5, decay=.8)
    np.testing.assert_array_equal(next_state[:, 1], [-4., 1.])
    for _ in range(5):
        next_state = advance(next_state, np.array([1.0, -1.0]), age_cap=5, decay=.8)
    np.testing.assert_array_equal(next_state[:, 1], [-5., 5.])


def test_hazard_reads_long_age_but_frozen_destination_receives_its_original_chart():
    state = np.array([[1.0, -30.0, .1], [1.0, 30.0, .1]])
    target, legacy = history_features(state, np.zeros((2,2)), np.array([3,3]), legacy_cap=21)
    np.testing.assert_allclose(target[:, 3], np.log(31.))
    np.testing.assert_allclose(legacy[:, 3], np.log(22.))
    np.testing.assert_array_equal(target[:, -1], [1., 0.])
    np.testing.assert_array_equal(legacy[0], legacy[1])
