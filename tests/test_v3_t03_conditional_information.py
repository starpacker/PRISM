import numpy as np

from prism.v3 import t03_conditional_information as info


def test_static_binding_does_not_depend_on_dynamic_peer():
    atoms = [[["A", 8, "CA"]], [["A", 19, "CA"]]]
    a = info.peer_features("distance", .54, .49, atoms, 8, dynamic=False)
    b = info.peer_features("distance", .54, .71, atoms, 8, dynamic=False)
    np.testing.assert_array_equal(a, b)
    x = info.peer_features("distance", .54, .49, atoms, 8, dynamic=True)
    y = info.peer_features("distance", .54, .71, atoms, 8, dynamic=True)
    np.testing.assert_array_equal(a[:-2], x[:-2])
    np.testing.assert_array_equal(x[:-2], y[:-2])
    assert not np.array_equal(x[-2:], y[-2:])


def test_survival_log_score_distinguishes_observed_and_right_censored_onsets():
    cdf = np.array([[.1, .4, .6], [.2, .3, .9]])
    result = info.onset_nll(cdf, [2, 4])
    np.testing.assert_allclose(result, -np.log([.3, .1]))
