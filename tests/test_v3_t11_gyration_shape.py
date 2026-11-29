import numpy as np

from prism.v3 import t11_gyration_shape as shape


def test_gyration_shape_is_invariant_to_rigid_motion_and_has_expected_limits():
    axes = np.eye(3)
    spherical = np.vstack([axes, -axes])
    linear = np.outer(np.arange(6), [2., 0., 0.])
    xyz = np.stack((spherical, linear))
    rotation, _ = np.linalg.qr(np.random.default_rng(8).normal(size=(3, 3)))
    radius, values = shape.measure(xyz, np.ones(6))
    rotated = shape.measure(xyz @ rotation + np.array([1., 15., 2.]), np.ones(6))
    np.testing.assert_allclose(rotated[0], radius, atol=1e-13)
    np.testing.assert_allclose(rotated[1], values, atol=1e-13)
    np.testing.assert_allclose(radius, [1., np.std(2. * np.arange(6))])
    np.testing.assert_allclose(values, [0., 1.], atol=1e-13)


def test_shape_regions_hold_whole_residues_and_are_disjoint():
    reference = np.arange(16, dtype=float).reshape(8, 2) @ np.array([[.5, 0., 2.], [0., .5, 0.]])
    masses = np.ones(8)
    residue = np.repeat(np.arange(4), 2)
    outer = shape.outer_partition(reference, masses, residue)
    np.testing.assert_array_equal(outer, [True, True, False, False, False, False, True, True])
    assert outer.sum() == (~outer).sum()
