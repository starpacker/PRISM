"""Score generated scalar-observable paths against a reference future label."""

from math import isclose
from numbers import Integral, Real

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from prism.v2.labels import FutureLabel, in_state
from prism.v2.taskspec import TaskSpec


def score_paths(
    task: TaskSpec, paths: np.ndarray, label: FutureLabel, *, survival: bool = False
) -> float:
    """Score an ensemble of shape ``(samples, future_frames)``.

    Both paths and labels exclude the decision frame. Path tasks use mean
    empirical CRPS. Threshold and first-passage tasks use event Brier. For
    first passage, ``survival=True`` averages Brier over all leads at which an
    onset could have completed its registered dwell by the end of the window.
    """
    prediction = task.prediction
    kind = prediction.type
    if kind not in {"path", "threshold", "first_passage"}:
        raise ValueError(f"no registered benchmark score for {kind}")
    if survival and kind != "first_passage":
        raise ValueError("survival scoring requires a first_passage task")
    horizon = task.horizon_frames
    if (not _is_integer(label.horizon_frames) or label.horizon_frames != horizon
            or not _is_integer(label.start)
            or label.start < 0):
        raise ValueError("label does not match the task's future window")
    paths = _real_array(paths, "paths")
    if paths.ndim != 2 or not len(paths) or paths.shape[1] != horizon:
        raise ValueError(f"paths must have shape (samples, {horizon}) with samples > 0")

    if kind == "path":
        truth = _real_array(label.values, "label values")
        if truth.shape != (horizon,):
            raise ValueError(f"label values must have shape ({horizon},)")
        return _mean_crps(paths, truth)
    if not isinstance(label.event, (bool, np.bool_)):
        raise ValueError("label must specify a boolean event")
    if not np.isfinite(prediction.threshold):
        raise ValueError("task threshold must be finite")
    states = in_state(paths, prediction.threshold, prediction.direction)
    if kind == "threshold":
        return float((states.any(axis=1).mean() - label.event) ** 2)

    dwell = task.dwell_frames
    if dwell > horizon:
        raise ValueError("dwell exceeds the task horizon")
    onsets = sliding_window_view(states, dwell, axis=1).all(axis=-1)
    truth_lead = _first_passage_lead(task, label, onsets.shape[1])
    if not survival:
        return float((onsets.any(axis=1).mean() - label.event) ** 2)
    forecast = np.logical_or.accumulate(onsets, axis=1).mean(axis=0)
    leads = np.arange(1, onsets.shape[1] + 1)
    return float(np.mean((forecast - (leads >= truth_lead)) ** 2))


def _real_array(values, name):
    array = np.asarray(values)
    if array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain finite real values")
    with np.errstate(over="ignore"):
        array = np.asarray(array, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite real values")
    return array


def _mean_crps(paths, truth):
    samples = len(paths)
    weights = 2 * np.arange(samples) - samples + 1
    with np.errstate(over="ignore", invalid="ignore"):
        residual = paths - truth
        spread = weights @ np.sort(residual, axis=0) / samples**2
        score = np.mean(np.abs(residual).mean(axis=0) - spread)
    if not np.isfinite(score):
        raise ValueError("paths and label values produced a non-finite CRPS")
    return float(score)


def _first_passage_lead(task, label, last_onset):
    if not isinstance(label.censored, (bool, np.bool_)) or label.censored == label.event:
        raise ValueError("label must record consistent first-passage censoring")
    if label.event:
        if not _is_integer(label.event_frame):
            raise ValueError("label event frame must be an integer")
        lead = int(label.event_frame) - int(label.start)
        if not 1 <= lead <= last_onset:
            raise ValueError("label event frame cannot complete its dwell within the horizon")
        time = lead * task.protocol.stride_ns
    else:
        if label.event_frame is not None:
            raise ValueError("censored label cannot have an event frame")
        lead = last_onset + 1
        time = task.horizon_frames * task.protocol.stride_ns
    if (not isinstance(label.event_time_ns, Real) or isinstance(label.event_time_ns, bool)
            or not isclose(label.event_time_ns, time, rel_tol=1e-12)):
        raise ValueError("label event or censoring time disagrees with the task stride")
    return lead


def _is_integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool)
