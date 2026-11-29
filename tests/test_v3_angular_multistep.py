import numpy as np

from prism.v3.angular_multistep import occupancy_and_jumps, rescale_odds


def test_odds_rescaling_preserves_probability_boundaries_and_neutral_paths():
    original = np.array([0., .25, .5, 1.])
    np.testing.assert_array_equal(rescale_odds(original, 1.), original)
    np.testing.assert_allclose(rescale_odds(original, 2.), [0., .4, 2/3, 1.])


def test_physical_jump_counts_begin_at_the_observed_region():
    out = np.array([[[-1., -1., 1.], [1., -1., -1.]]])
    occupation, jumps = occupancy_and_jumps(out, [1.], leads=(1,2,3), thresholds=(1,2))
    np.testing.assert_allclose(jumps, [[[.5, 0], [1., 0], [1., .5]]])
    np.testing.assert_allclose(occupation.sum(-1), 1.)
    assert float(occupation[0,1].max()) == 1.
