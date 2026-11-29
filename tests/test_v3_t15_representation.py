import numpy as np

from prism.v3 import t15_representation as probe


def test_quantile_readout_handles_crossing_and_contact_lattice():
    fitted = np.array([[.4, .81, .6, 1.2, -.1, .94, .9]])
    q = probe.endpoint_counts(fitted, np.array([20]), 48)
    assert q.shape == (1, 48)
    assert (np.diff(q, axis=1) >= 0).all()
    assert q.min() == 0 and q.max() == 20


def test_intact_target_and_common_static_are_equal_across_spatial_roles():
    total = np.array([[20, 17, 16]])
    shape = np.array([[5, 3, 4]])
    common = np.array([[1., 2.]])
    baseline = probe.features(total, None, 20, [7., 3.], common, "intact")
    augmented = probe.features(total, shape, 20, [7., 3.], common, "intact")
    np.testing.assert_array_equal(augmented[:, :baseline.shape[1]], baseline)
