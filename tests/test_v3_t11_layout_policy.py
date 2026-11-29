import numpy as np

from prism.v3 import t11_layout_policy as policy


def test_conditional_action_uses_sign_of_out_of_sample_relative_risk():
    signal = np.linspace(-1., 1., 32)
    x = np.zeros((len(signal), 2, 2))
    x[..., 0] = signal[:, None]
    y = np.column_stack((np.full(len(signal), .1), .1 - .04 * signal))
    params = policy.fit(x, y, np.ones(len(signal)), ridge=.05)
    pred = policy.risks(params, x[[0, -1]])
    np.testing.assert_array_equal(pred.argmin(1), [0, 1])


def test_shape_intervention_changes_only_the_two_region_descriptors():
    role = ("time", "global", "outer", "inner")
    rg = np.array([[2.0, 2.1, 2.2]])
    peer = np.arange(9, dtype=float).reshape(1, 3, 3)
    constants = np.zeros((1, 5))
    a = policy.features(rg, peer, constants, np.array([2.5]), role, "full")
    b = policy.features(rg, peer, constants, np.array([2.5]), role, "swap")
    np.testing.assert_array_equal(a[:, :2], b[:, :2])
    np.testing.assert_array_equal(a[:, 2], b[:, 3])
    np.testing.assert_array_equal(a[:, 3], b[:, 2])
