import numpy as np
import pytest

from scripts import v2_benchmark_mdcath_t07 as coverage


def test_regional_state_round_trips_and_scores_only_sustained_future_crossings():
    from scripts.v2_benchmark_mdcath_t07_controls import encode_loss, event_probabilities

    # An event at exactly the threshold needs three consecutive future frames.
    loss = np.array([[0.25, 0.25, 0.25, 0.0], [0.25, 0.0, 0.5, 1.0]])
    paths = encode_loss(loss, 4)[None, ..., None]
    np.testing.assert_array_equal(event_probabilities(paths, 4), [0.5])
    assert coverage.event_labels(np.r_[0.0, loss[0]], [0], 4)["positive_onset_frames"] == [[0, 1]]
    with pytest.raises(ValueError, match="residue counts"):
        encode_loss(np.array([0.26]), 4)


def test_case_pairing_preserves_risk_set_and_gives_only_allowed_prefixes():
    from scripts.v2_benchmark_mdcath_t07_controls import pair_windows

    values = np.array([0., 0.25, 0., 0.25, 0.25, 0.25, 0., 0.])
    starts = [2, 3]
    expected = coverage.event_labels(values, starts, horizon=4)
    origins, histories, onsets = pair_windows(values, starts, expected, width=3, horizon=4)
    np.testing.assert_array_equal(origins, [2])
    np.testing.assert_array_equal(histories, [[0., 0.25, 0.]])
    assert onsets == [3]
    with pytest.raises(ValueError, match="risk set"):
        pair_windows(values, starts, {**expected, "eligible_origins": [3]}, width=3, horizon=4)
    with pytest.raises(ValueError, match="history"):
        pair_windows(values, [0], coverage.event_labels(values, [0], 4), width=3, horizon=4)
