import numpy as np

from prism.v3 import angular_emission as emission
from prism.v3.angular_phase import GAP, angle_bins, physical_states, train_emissions


def test_group_emission_backs_off_exactly_without_support():
    families = np.zeros(32, dtype=int)
    current = np.full(32, -1.05)
    following = np.full(32, -.75)
    group = np.zeros_like(families)
    base = train_emissions(families, current, following)
    conditioned = emission.fit_table(base, families, group, current, following, groups=2, strength=32.)
    np.testing.assert_array_equal(conditioned[1], base)
    np.testing.assert_array_equal(conditioned[0, 1], base[1])
    bucket, state = angle_bins(current)[0], physical_states(following)[0]
    assert not np.array_equal(conditioned[0, 0, bucket, state], base[0, bucket, state])


def test_conditional_sampling_respects_all_selected_angular_regions():
    rng = np.random.default_rng(42)
    current = rng.uniform(-np.pi, np.pi, 1024)
    future = rng.uniform(-np.pi, np.pi, len(current))
    families = rng.integers(2, size=len(current))
    group = rng.integers(3, size=len(current))
    base = train_emissions(families, current, future)
    conditioned = emission.fit_table(base, families, group, current, future, groups=3, strength=32.)
    state = rng.integers(GAP + 1, size=len(current))
    sample = emission.sample(conditioned, families, group, current, state,
                             rng.random(len(current)), rng.random(len(current)))
    np.testing.assert_array_equal(physical_states(sample), state)


def test_dwell_groups_use_only_stored_age_and_activity():
    state = np.array([[1., -21., .09], [-1., 21., .09], [1., -21., .1], [1., 21., .5]])
    family = np.array([0, 0, 0, 1])
    group = emission.dwell_groups(state, family, np.array([.1, .4]))
    np.testing.assert_array_equal(group, [1, 0, 3, 2])
