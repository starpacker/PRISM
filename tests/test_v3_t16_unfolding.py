import numpy as np
import pytest

from prism.v3.t16_unfolding import eligible, first_onsets, joint_margin, passage_cdf, window_outcomes


NATIVE = np.array([.9, 1., .1])
ENTERED = np.array([.6, 1.2, .5])
EVENT = (.65, 1.10, .35)
START = (.80, 1.05, .25)


def test_joint_state_requires_simultaneous_predicates_for_all_dwell_frames():
    asynchronous = np.array([[.6, 1., .1], [.6, 1., .1], [.9, 1.2, .1], [.9, 1.2, .1],
                             [.9, 1, .5], [.9, 1, .5]])
    assert first_onsets(joint_margin(asynchronous, EVENT) > 0, 2) == 0
    assert window_outcomes(np.tile(NATIVE, (3, 1)), asynchronous, EVENT, START, 6, 2)["asynchronous"]
    together = np.array([NATIVE, ENTERED, ENTERED, NATIVE, ENTERED, ENTERED])
    assert first_onsets(joint_margin(together, EVENT) > 0, 2) == 2
    assert passage_cdf(np.stack((asynchronous, together)), EVENT, 2).tolist() == [0., .5, .5, .5, .5]


def test_censored_future_preserves_last_identifiable_onset():
    prefix = np.tile(NATIVE, (3, 1))
    result = window_outcomes(prefix, np.array([NATIVE, ENTERED]), EVENT, START, 5, 2)
    assert result["status"] == "data_censored"
    assert result["event_lead"] is None and result["identifiable_through"] == 1
    partial_event = window_outcomes(prefix, np.array([NATIVE, ENTERED, ENTERED]), EVENT, START, 5, 2)
    assert partial_event["status"] == "event" and partial_event["event_lead"] == 2
    full = window_outcomes(prefix, np.tile(NATIVE, (5, 1)), EVENT, START, 5, 2)
    assert full["status"] == "administrative_censor" and full["identifiable_through"] == 4
    short = window_outcomes(prefix, np.array([ENTERED]), EVENT, START, 5, 2)
    assert short["status"] == "insufficient_followup" and short["identifiable_through"] == 0


def test_prefix_eligibility_is_strict_and_independent_of_future():
    prefix = np.tile(NATIVE, (3, 1))
    prefix[0, 0] = START[0]
    assert not eligible(prefix, START)
    with pytest.raises(ValueError, match="eligible"):
        window_outcomes(prefix, np.tile(ENTERED, (5, 1)), EVENT, START, 5, 2)
    boundary = np.array([[EVENT[0], 1.2, .5]])
    assert joint_margin(boundary, EVENT).item() == 0
