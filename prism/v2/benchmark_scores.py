"""Score generated scalar-observable paths against a reference future label."""

from dataclasses import replace
from math import isclose
from numbers import Integral, Real

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from prism.v2.labels import FutureLabel, circular_initial_core, in_state
from prism.v2.operators import Structure, execute
from prism.v2.taskspec import TaskSpec


def score_paths(
    task: TaskSpec, paths: np.ndarray, label: FutureLabel, *, survival: bool | None = None,
    prefix: np.ndarray | None = None,
) -> float:
    """Score an ensemble of shape ``(samples, future_frames)``.

    Both paths and labels exclude the decision frame. Path tasks use mean
    empirical CRPS. Threshold and first-passage tasks use event Brier. For
    first passage, ``survival=True`` averages Brier over all leads at which an
    onset could have completed its registered dwell by the end of the window.
    Circular first passage uses that onset score by default and needs the
    permitted angular prefix to identify its initial core. Setting
    ``survival=False`` explicitly gives its terminal Brier.
    """
    prediction = task.prediction
    kind = prediction.type
    if kind not in {"path", "threshold", "first_passage", "circular_first_passage"}:
        raise ValueError(f"no registered benchmark score for {kind}")
    if survival and kind not in {"first_passage", "circular_first_passage"}:
        raise ValueError("survival scoring requires a first_passage task")
    horizon = task.horizon_frames
    if (not _is_integer(label.horizon_frames) or label.horizon_frames != horizon
            or not _is_integer(label.start)
            or label.start < 0):
        raise ValueError("label does not match the task's future window")
    paths = _real_array(paths, "paths")
    if paths.ndim != 2 or not len(paths) or paths.shape[1] != horizon:
        raise ValueError(f"paths must have shape (samples, {horizon}) with samples > 0")

    if kind == "circular_first_passage":
        cdf = circular_passage_cdf(task, prefix, paths)
        return score_passage_cdf(task, cdf, label, survival=True if survival is None else survival)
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


def circular_passage_cdf(task: TaskSpec, prefix: np.ndarray, paths: np.ndarray) -> np.ndarray:
    """Read a cumulative first-onset probability from generated angles and a permitted angular prefix."""
    initial = circular_initial_core(task, prefix)
    if initial is None:
        raise ValueError("observed prefix is ineligible for circular first passage")
    paths = np.asarray(paths)
    if paths.ndim != 2 or not len(paths) or paths.shape[1] != task.horizon_frames:
        raise ValueError("generated angular paths must span the full declared horizon")
    states = task.prediction.circular_cores.classify(paths)
    segments = sliding_window_view(states, task.dwell_frames, axis=-1)
    entered = (segments[..., 0] >= 0) & (segments[..., 0] != initial)
    onsets = entered & (segments == segments[..., :1]).all(axis=-1)
    return np.logical_or.accumulate(onsets, axis=-1).mean(axis=0)


def circular_cdf_from_coordinates(task: TaskSpec, prefix: np.ndarray, reference: Structure,
                                  generated_xyz_nm: np.ndarray) -> np.ndarray:
    """Apply the task observable to independently generated Cartesian paths in the declared atom order."""
    xyz = np.asarray(generated_xyz_nm)
    if (reference.n_frames != 1 or xyz.ndim != 4 or not len(xyz)
            or xyz.shape[1:] != (task.horizon_frames, reference.n_atoms, 3)):
        raise ValueError("generated coordinates require (samples, horizon, atoms, 3) and one static reference")
    geometry = replace(reference, xyz_nm=xyz.reshape(-1, reference.n_atoms, 3))
    return circular_passage_cdf(task, prefix, execute(task.observable, geometry).reshape(xyz.shape[:2]))


def score_passage_cdf(task: TaskSpec, cdf: np.ndarray, label: FutureLabel, *, survival=True) -> float:
    """Score one declared first-passage CDF at identifiable onset leads or its terminal lead."""
    if task.prediction.type not in {"first_passage", "circular_first_passage"}:
        raise ValueError("an onset CDF requires a first-passage task")
    if (not _is_integer(label.horizon_frames) or label.horizon_frames != task.horizon_frames
            or not _is_integer(label.start) or label.start < 0 or not isinstance(label.event, (bool, np.bool_))):
        raise ValueError("label does not match the first-passage window")
    last = task.horizon_frames - task.dwell_frames + 1
    cdf = _real_array(cdf, "CDF")
    if (last < 1 or cdf.shape != (last,) or np.any((cdf < 0) | (cdf > 1)) or np.any(np.diff(cdf) < 0)):
        raise ValueError("CDF must give a cumulative probability at each identifiable onset")
    truth_lead = _first_passage_lead(task, label, last)
    if not survival:
        return float((cdf[-1] - label.event) ** 2)
    return float(np.mean((cdf - (np.arange(1, last + 1) >= truth_lead)) ** 2))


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
