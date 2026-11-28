import numpy as np
import pytest

from scripts import v2_benchmark_atlas_rotamer_context as bench


def test_site_swap_preserves_queried_torsion_and_uses_other_physical_distance():
    pairs = np.array([[[0.0, 0.2], [np.pi / 2, 0.4]],
                      [[np.pi, 0.9], [-np.pi / 2, 1.8]]])
    observed = bench.site_channels(pairs, 0, (0.1, 0.9), swap=True)
    np.testing.assert_allclose(observed[:, 0], [0, 1], atol=1e-12)
    np.testing.assert_allclose(observed[:, 1], [1, 0], atol=1e-12)
    np.testing.assert_allclose(observed[:, 2], [0, np.log(2)], atol=1e-12)
    own = bench.site_channels(pairs, 0, (0.1, 0.9), swap=False)
    np.testing.assert_allclose(own[:, 2], np.log([2, 4]))


def test_elapsed_age_and_auxiliary_features_can_only_use_a_complete_allowed_prefix():
    x = np.stack((np.zeros((2, 21)), np.ones((2, 21)), np.zeros((2, 21))), axis=-1)
    with pytest.raises(ValueError, match='21'):
        bench.prefix_features(x[:, :-1])
    features = bench.prefix_features(x)
    x[1, 5:11, 2] = 1
    varied = bench.prefix_features(x)
    np.testing.assert_array_equal(features[0], varied[0])
    assert np.any(features[1] != varied[1])
