import numpy as np
import pytest

from prism.v3.q3_closure import density_scores, disjoint_donors, observed_features


def test_closure_state_uses_only_prefix_and_preserves_contact_coordinates():
    total = [[4, 2, 2]]
    subgroup = [[1, 1, 0]]
    soft = [[[0.95, 0.03], [0.60, 0.02], [0.55, -0.03]]]
    base, history, geometry = observed_features(total, subgroup, soft, 4, 1, 1.0, (1.0, 1.0))
    np.testing.assert_allclose(base, [[0.625, -0.03125, 0.5, -0.125, np.log(4)]])
    np.testing.assert_allclose(history, [[1, 0, 0.5, 0.125, 0.5, -0.125]])
    np.testing.assert_allclose(geometry, [[0.95, 0.03, 0.60, 0.02, 0.55, -0.03]])
    with pytest.raises(ValueError):
        observed_features(total, subgroup, [soft[0][1:]], 4, 1, 1.0, (1.0, 1.0))


def test_negative_control_donors_are_disjoint_and_a_permutation():
    groups = np.array(["a", "b", "a", "d", "c", "b", "c", "d"])
    donors = disjoint_donors(groups, 42)
    np.testing.assert_array_equal(np.sort(donors), np.arange(len(groups)))
    assert np.all(groups[donors] != groups)
    with pytest.raises(ValueError):
        disjoint_donors(["a", "a", "b"], 42)


def test_joint_density_scores_use_covariance_and_report_marginals():
    target = [[1, 1], [1, -1]]
    mean = [[0, 0], [0, 0]]
    spread = np.broadcast_to([[1, 0], [0.6, 0.8]], (2, 2, 2))
    risk = density_scores(target, mean, spread)
    np.testing.assert_allclose(risk["nll"], np.log(2*np.pi*0.8)+np.array([0.625, 2.5]))
    np.testing.assert_array_equal(risk["covered90"], np.ones((2, 2), dtype=bool))
    np.testing.assert_array_equal(risk["squared"], np.ones((2, 2)))
