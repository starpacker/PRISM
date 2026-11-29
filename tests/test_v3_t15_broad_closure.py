import numpy as np

from prism.v3 import t15_broad_closure as closure


def test_old_count_readout_and_broad_geometry_ignore_rigid_motion():
    rng = np.random.default_rng(12)
    xyz = rng.normal(size=(6, 25, 3, 3)) * .2
    alignment, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    sec = np.full((6, 25), b'H')
    q, x, d, _ = closure.describe(xyz, sec)
    transformed = closure.describe(xyz @ alignment + [1., 0., -2.], sec)
    np.testing.assert_array_equal(q, transformed[0])
    np.testing.assert_allclose(x, transformed[1], atol=1e-12)
    np.testing.assert_array_equal(d, transformed[2])


def test_integer_gaussian_covers_boundaries_and_normalizes():
    n = 40
    k = np.arange(n+1)
    for mean, sd in [(0., .003), (.3, .07), (1., .001)]:
        ll = closure.log_mass(k, n, mean, sd)
        assert np.isfinite(ll).all()
        np.testing.assert_allclose(np.exp(ll).sum(), 1.)
