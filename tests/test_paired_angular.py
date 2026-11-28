import numpy as np
import pytest

from prism.v3.paired_angular import paired_uniforms, shuffled_partner


def test_shared_innovation_preserves_uniform_marginals_and_changes_dependence():
    noise = np.random.default_rng(3).standard_normal((160, 120, 2, 2))
    independent = paired_uniforms(noise, 0.)
    coupled = paired_uniforms(noise, .65)
    np.testing.assert_array_equal(independent[0], coupled[0])
    np.testing.assert_array_equal(independent[..., 1], coupled[..., 1])
    assert np.mean(coupled[..., 0]) == pytest.approx(.5, abs=.007)
    assert np.corrcoef(coupled[0, ..., 0].ravel(), coupled[1, ..., 0].ravel())[0, 1] > .58
    assert abs(np.corrcoef(independent[0, ..., 0].ravel(), independent[1, ..., 0].ravel())[0, 1]) < .03


def test_partner_shuffle_moves_whole_paths_and_keeps_each_marginal():
    paired = np.arange(30).reshape(2, 3, 5)
    shuffled = shuffled_partner(paired, np.array([2, 0, 1]))
    np.testing.assert_array_equal(shuffled[0], paired[0])
    np.testing.assert_array_equal(shuffled[1], paired[1, [2, 0, 1]])
    with pytest.raises(ValueError, match="permutation"):
        shuffled_partner(paired, np.array([2, 0, 0]))
