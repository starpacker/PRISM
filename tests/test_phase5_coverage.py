import numpy as np

from scripts.audit_phase5_event_windows import event_counts


def test_candidate_hit_requires_time_to_confirm_dwell_and_eligible_start():
    t = np.arange(0, 10, dtype=float)
    states = np.array(list("AAIIBBBIII"))
    assert event_counts(t, states, 2, 1, 4) == {"complete": True, "eligible": True, "hit": False}
    assert event_counts(t, states, 2, 1, 5) == {"complete": True, "eligible": True, "hit": True}
    assert event_counts(t, states, 2, 2, 6) == {"complete": True, "eligible": False, "hit": False}


def test_incomplete_reference_remains_censored_even_with_no_observed_hit():
    t = np.arange(0, 5, dtype=float)
    states = np.array(list("AAIII"))
    assert event_counts(t, states, 2, 1, 5) == {"complete": False, "eligible": True, "hit": False}
