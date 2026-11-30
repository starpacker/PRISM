"""Tests for independent future-label computation (design v2.0 §3).

The label must (a) read only the future window, (b) censor honestly at the
trajectory end, and (c) never overlap the observed history.
"""
import numpy as np
import pytest

from prism.v2 import labels, taskspec


def _task(prediction, history_ns=1.0, stride_ns=0.1):
    return taskspec.parse_task({
        "observable": {"op": "distance", "a": "A:1:CA", "b": "A:40:CA"},
        "prediction": {**prediction, "unit": "nm"},
        "protocol": {"observed_history_ns": history_ns, "stride_ns": stride_ns},
    })


def test_path_label_starts_after_decision_time():
    task = _task({"type": "path", "horizon_ns": 1.0})
    values = np.arange(100.0)
    label = labels.label_future(task, values, start=10)
    assert task.horizon_frames == 10
    np.testing.assert_allclose(label.values, values[11:21])
    assert label.values[0] == 11.0


def test_threshold_label_reads_only_future():
    task = _task({"type": "threshold", "horizon_ns": 1.0,
                  "threshold": 50.0, "direction": "above"})
    values = np.zeros(60)
    values[15] = 99.0                       # inside window [11,20]
    assert labels.label_future(task, values, 10).event is True
    values2 = np.zeros(60)
    values2[10] = 99.0                      # decision frame — not the future
    assert labels.label_future(task, values2, 10).event is False


def test_first_passage_dwell_and_censoring():
    task = _task({"type": "first_passage", "horizon_ns": 1.0,
                  "threshold": 1.0, "direction": "above", "dwell_ns": 0.3})
    values = np.zeros(40)
    values[13:16] = 2.0                     # three consecutive frames
    label = labels.label_future(task, values, 10)
    assert label.event and not label.censored
    # onset frame is values[13]; 3 frames of dwell = 0.3 ns elapsed
    assert label.event_frame == 13
    assert label.event_time_ns == pytest.approx(0.3)

    short = np.zeros(40)                    # only two frames above
    short[13:15] = 2.0
    label = labels.label_future(task, short, 10)
    assert not label.event and label.censored


def test_transition_records_start_and_end_state():
    task = _task({"type": "transition", "horizon_ns": 1.0,
                  "threshold": 0.5, "direction": "above"})
    values = np.zeros(40)
    values[10] = 1.0
    values[20] = 1.0
    label = labels.label_future(task, values, 10)
    assert label.state_at_start is True
    assert label.state_at_end is True


def test_window_must_fit_inside_trajectory():
    task = _task({"type": "path", "horizon_ns": 1.0})
    with pytest.raises(ValueError):
        labels.label_future(task, np.zeros(15), start=10)


def test_candidate_starts_respect_history_and_horizon():
    task = _task({"type": "path", "horizon_ns": 1.0}, history_ns=1.0)
    starts = labels.candidate_starts(60, task)
    assert starts.start == task.protocol.history_frames - 1
    assert all(s + task.horizon_frames < 60 for s in starts)


def test_in_state_direction():
    x = np.array([0.0, 1.0, 2.0])
    np.testing.assert_array_equal(labels.in_state(x, 1.0, "above"), [False, False, True])
    np.testing.assert_array_equal(labels.in_state(x, 1.0, "below"), [True, False, False])
    with pytest.raises(ValueError):
        labels.in_state(x, 1.0, "sideways")