import pytest

from prism.gating import sustained_visits


def test_intermediate_frame_resets_visit_and_last_frame_counts_for_dwell():
    result = sustained_visits(["B", "I", "B", "B", "B"], [0., .01, .02, .03, .04], "B", .02)
    assert len(result) == 1
    assert result[0]["enter_ns"] == .02
    assert not result[0]["left_censored"] and result[0]["right_censored"]


def test_grid_uses_observed_span_and_rejects_duplicate_times():
    assert not sustained_visits(["A", "B"], [0., .01], "B", .01)
    with pytest.raises(ValueError):
        sustained_visits(["B", "B"], [0., 0.], "B", .01)
