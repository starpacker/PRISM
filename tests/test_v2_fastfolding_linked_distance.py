import numpy as np
import pytest

from scripts.v2_fastfolding_linked_distance import partition_distances
from scripts.v2_score_fastfolding_persistence import persistence_crps


def test_t01_frozen_fraction_and_origin_boundary():
    ca = np.arange(6)
    xyz_angstrom = np.zeros((4, 6, 3))
    xyz_angstrom[:, :, 0] = (np.arange(4)[:, None] + 1) * np.arange(6)[None, :]
    fractions = [[[1, 5], [4, 5]], [[2, 5], [3, 5]]]

    prefix, truth = partition_distances(xyz_angstrom, ca, fractions, 2, 2)

    np.testing.assert_allclose(prefix, [[.3, .1], [.6, .2]])
    np.testing.assert_allclose(truth, [[.9, .3], [1.2, .4]])

    with pytest.raises(ValueError, match="frame count"):
        partition_distances(xyz_angstrom, ca, fractions, 3, 2)


def test_t01_future_coordinates_are_absent_from_prefix_output():
    xyz = np.random.default_rng(19).normal(size=(7, 6, 3))
    ca = np.arange(6)
    args = (ca, [[[1, 5], [4, 5]]], 2, 5)
    prefix, truth = partition_distances(xyz, *args)
    xyz[2:] *= 2
    same_prefix, updated_truth = partition_distances(xyz, *args)
    np.testing.assert_array_equal(prefix, same_prefix)
    np.testing.assert_allclose(updated_truth, truth * 2)


def test_fastfolding_persistence_scores_each_query_from_last_observed_frame():
    observed = [[99., 99.], [1., 2.]]
    future = [[1., 4.], [4., 5.], [1., 3.]]

    np.testing.assert_allclose(persistence_crps(observed, future), [1., 2.])


def test_expanded_clock_windows_use_prespecified_interior_nonoverlapping_origins():
    from scripts.v2_fastfolding_expand_distance import interior_windows

    assert interior_windows(100, 500, count=3, frames=91) == [200, 300, 400]
    with pytest.raises(ValueError, match="nonoverlapping"):
        interior_windows(100, 450, count=3, frames=91)
