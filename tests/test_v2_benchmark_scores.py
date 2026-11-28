from dataclasses import replace

import numpy as np
import pytest

from prism.v2.benchmark_scores import score_paths
from prism.v2.labels import label_future
from prism.v2.taskspec import parse_task


def task_for(prediction_type, **options):
    return parse_task({
        "observable": {"op": "gyration"},
        "prediction": {"type": prediction_type, "horizon_ns": 2.0, "unit": "nm", **options},
        "protocol": {"observed_history_ns": 0.0, "stride_ns": 0.5},
    })


def test_path_scores_empirical_crps_then_averages_leads():
    task = task_for("path", horizon_ns=1.0)
    label = label_future(task, [999, 1, 7], start=0)
    assert score_paths(task, [[0, 3], [2, 5]], label) == pytest.approx(1.5)


def test_threshold_brier_obeys_strict_direction():
    task = task_for("threshold", threshold=1.0, direction="below")
    label = label_future(task, [0, 2, 2, 1, 2], start=0)
    paths = [[1, 1, 1, 1], [2, 0, 2, 2], [1, -1, 1, 1], [2, 2, 2, 2]]
    assert score_paths(task, paths, label) == pytest.approx(0.25)


@pytest.mark.parametrize(
    "truth, endpoint, onset",
    [
        ([0, 0, 2, 2], 0.0625, 0.125),
        ([0, 0, 0, 2], 0.5625, 0.875 / 3),
    ],
)
def test_first_passage_scores_only_onsets_with_observable_full_dwell(truth, endpoint, onset):
    task = task_for("first_passage", threshold=1.0, direction="above", dwell_ns=1.0)
    label = label_future(task, [7, 7, 0, *truth], start=2)
    paths = [[2, 2, 0, 0], [0, 2, 2, 0], [0, 0, 2, 2], [0, 1, 2, 1]]
    assert score_paths(task, paths, label) == pytest.approx(endpoint)
    assert score_paths(task, paths, label, survival=True) == pytest.approx(onset)


def test_first_passage_supports_longer_dwells_in_below_direction():
    task = task_for("first_passage", threshold=1.0, direction="below", dwell_ns=1.5)
    label = label_future(task, [7, 2, 0, 0, 0], start=0)
    paths = [[0, 0, 0, 2], [2, 0, 0, 0], [0, 0, 1, 0]]
    assert score_paths(task, paths, label, survival=True) == pytest.approx(1 / 9)


@pytest.mark.parametrize("paths", [np.empty((0, 4)), [1, 2, 3, 4], [[1, 2]], [[0, 0, np.inf, 0]]])
def test_rejects_malformed_or_nonfinite_prediction_paths(paths):
    task = task_for("path")
    label = label_future(task, [0, 1, 2, 3, 4], start=0)
    with pytest.raises(ValueError, match="paths"):
        score_paths(task, paths, label)


@pytest.mark.parametrize("values", [None, np.ones((4, 1)), np.array([1, 2, 3, np.nan])])
def test_rejects_malformed_or_nonfinite_reference_paths(values):
    task = task_for("path")
    label = label_future(task, [0, 1, 2, 3, 4], start=0)
    with pytest.raises(ValueError, match="label"):
        score_paths(task, [[1, 2, 3, 4]], replace(label, values=values))


@pytest.mark.parametrize(
    "changes",
    [
        {"horizon_frames": 3},
        {"horizon_frames": 4.0},
        {"start": True},
        {"event_frame": 4},
        {"event_frame": True},
        {"event_time_ns": 1.0},
        {"event_time_ns": "0.5"},
        {"censored": True},
    ],
)
def test_rejects_first_passage_label_on_an_incompatible_grid(changes):
    task = task_for("first_passage", threshold=1.0, direction="above", dwell_ns=1.0)
    label = label_future(task, [0, 2, 2, 0, 0], start=0)
    with pytest.raises(ValueError, match="label"):
        score_paths(task, [[0, 2, 2, 0]], replace(label, **changes), survival=True)


def test_rejects_an_unobservable_dwell():
    task = task_for("first_passage", threshold=1.0, direction="above", dwell_ns=2.5)
    label = label_future(
        task_for("first_passage", threshold=1.0, direction="above", dwell_ns=1.0),
        [0, 2, 2, 2, 2],
        start=0,
    )
    with pytest.raises(ValueError, match="dwell"):
        score_paths(task, [[2, 2, 2, 2]], label)


@pytest.mark.parametrize("kind", ["occupancy", "transition"])
def test_unregistered_scoring_types_fail_explicitly(kind):
    task = task_for(kind, threshold=1.0, direction="above")
    label = label_future(task, [0, 2, 2, 2, 2], start=0)
    with pytest.raises(ValueError, match=kind):
        score_paths(task, [[2, 2, 2, 2]], label)
