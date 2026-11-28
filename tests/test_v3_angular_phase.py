import numpy as np
import pytest

from prism.v3.angular_phase import (
    block_labels, emit_angles, phase_features, sample_paths, train_emissions,
)
from prism.v3.t03_critics import CORES


def test_block_labels_measure_physical_activity_without_a_query_basin():
    stable = np.deg2rad([-60, -60, -60, -60, -60])
    jumping = np.deg2rad([-60, -60, 60, 60, 180])
    assert block_labels(stable) == 0
    assert block_labels(jumping) == 2


def test_phase_features_depend_on_each_of_three_legal_physical_samples():
    prefix = np.deg2rad([60, -60, -60])
    stable = np.deg2rad([-60, -60, -60])
    static = np.array([.3, .4])
    assert np.any(phase_features(prefix[None], static[None], [0]) !=
                  phase_features(stable[None], static[None], [0]))
    with pytest.raises(ValueError, match="three"):
        phase_features(prefix[1:][None], static[None], [0])


def test_emissions_always_land_inside_the_sampled_core_or_gap():
    current = np.deg2rad([-60, 60, 180, 0, -60, -60])
    next_state = np.array([0, 1, 2, 3, 1, 2])
    recorded = np.deg2rad([-58, 58, 177, 2, 54, 176])
    families = np.zeros(len(current), dtype=int)
    model = train_emissions(families, current, recorded)
    actual = emit_angles(model, families, current, next_state, [.3, .9, .2, .3, .4, .1], [.5] * len(current))
    classified = CORES.classify(actual)
    np.testing.assert_array_equal(np.where(classified < 0, 3, classified), next_state)
    assert np.all((-np.pi <= actual) & (actual < np.pi))


def test_free_sampling_is_reproducible_and_feeds_back_sampled_core():
    class Transition:
        classes_ = np.array([0, 1, 2, 3])

        def predict_proba(self, data):
            out = np.zeros((len(data), 4))
            is_negative = data[:, 2] < 0
            out[:, 0] = ~is_negative
            out[:, 1] = is_negative
            return out

    history = np.deg2rad([[-60, -60, -60]])
    model = train_emissions([0, 0], np.deg2rad([-60, 60]), np.deg2rad([60, -60]))
    draws = np.full((1, 2, 4, 3), .5)
    actual = sample_paths(Transition(), model, history, [[.2]], [0], draws)
    np.testing.assert_equal(CORES.classify(actual), [[[1, 0, 1, 0], [1, 0, 1, 0]]])
    np.testing.assert_equal(actual, sample_paths(Transition(), model, history, [[.2]], [0], draws))
