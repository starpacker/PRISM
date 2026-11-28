import numpy as np
import pytest

from prism.v3.q3_partition_relaxation import adjust_partition


def test_identity_and_drift_change_preserve_aggregate_equation():
    source = dict(coef=[[2., 3.], [4., -1.]], offset=[.5, -.2],
                  conditional_noise=[[[[2., 0.], [.4, .5]]]])
    assert adjust_partition(source, damping=1., noise=1.) == source
    model = adjust_partition(source, damping=2., noise=1.)
    assert source["coef"] == [[2., 3.], [4., -1.]]
    assert model["coef"] == [[2., 6.], [4., -2.]]
    assert model["offset"] == [.5, -.4]
    assert model["conditional_noise"] == source["conditional_noise"]


def test_independent_noise_arm_preserves_aggregate_variance_and_cross_covariance():
    source = dict(coef=[[2., 3.], [4., -1.]], offset=[.5, -.2],
                  conditional_noise=[[[[2., 0.], [.4, .5]]]])
    model = adjust_partition(source, damping=1., noise=.5)
    lhs = np.asarray(model["conditional_noise"])[0, 0]
    rhs = np.asarray(source["conditional_noise"])[0, 0]
    delta = lhs @ lhs.T - rhs @ rhs.T
    np.testing.assert_allclose(delta, [[0., 0.], [0., -.1875]])
    with pytest.raises(ValueError):
        adjust_partition(source, damping=1., noise=-.5)
