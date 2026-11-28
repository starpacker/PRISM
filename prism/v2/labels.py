"""Independent future-label computation.

Labels are always computed from the real trajectory with a stride taken from
the data, never from model output.  Every prediction type returns the amount of
information a model cannot see at the decision time (the future window), plus
an explicit censoring flag for first-passage events.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from prism.v2.taskspec import CompoundTaskSpec, TaskSpec


@dataclass(frozen=True)
class FutureLabel:
    start: int
    horizon_frames: int
    values: np.ndarray | None = None       # path
    event: bool | None = None              # threshold / first_passage
    event_frame: int | None = None         # first_passage, absolute index
    event_time_ns: float | None = None
    censored: bool | None = None
    occupancy: float | None = None         # occupancy
    state_at_start: bool | None = None     # transition
    state_at_end: bool | None = None

    def as_dict(self):
        return {
            "start": self.start,
            "horizon_frames": self.horizon_frames,
            "event": self.event,
            "event_frame": self.event_frame,
            "event_time_ns": self.event_time_ns,
            "censored": self.censored,
            "occupancy": self.occupancy,
            "state_at_start": self.state_at_start,
            "state_at_end": self.state_at_end,
        }


def in_state(values: np.ndarray, threshold: float, direction: str) -> np.ndarray:
    if direction == "above":
        return values > threshold
    if direction == "below":
        return values < threshold
    raise ValueError(f"unknown direction {direction!r}")


def circular_initial_core(task: TaskSpec, prefix: np.ndarray) -> int | None:
    """Return the core established by the legal observed prefix, or None for a gap or unsettled start."""
    cores = task.prediction.circular_cores
    prefix = np.asarray(prefix)
    if cores is None or prefix.shape != (task.protocol.history_frames,):
        raise ValueError("circular eligibility requires exactly the declared angular prefix")
    states = cores.classify(prefix)[-cores.initial_dwell_frames:]
    return int(states[0]) if states[0] >= 0 and (states == states[0]).all() else None


def conjunction_initial_cores(task: CompoundTaskSpec, prefix: np.ndarray) -> tuple[int | None, ...] | None:
    """Return the declared initial circular cores, or None if any leaf is ineligible."""
    values = np.asarray(prefix)
    leaves = task.leaves
    if values.shape != (len(leaves), task.protocol.history_frames) or not np.isfinite(values).all():
        raise ValueError("conjunction requires one complete observed prefix per leaf")
    cores = []
    for leaf, series in zip(leaves, values, strict=True):
        core = None
        if leaf.prediction.type == "circular_first_passage":
            core = circular_initial_core(leaf, series)
            if core is None:
                return None
        cores.append(core)
    return tuple(cores)


def candidate_starts(n_frames: int, task: TaskSpec | CompoundTaskSpec) -> range:
    """Starts with a full observed-history prefix and a full future window."""
    history = task.protocol.history_frames
    horizon = task.horizon_frames
    first = max(history - 1, 0)
    last = n_frames - horizon          # inclusive start must satisfy s+horizon < n_frames
    return range(first, max(first, last))


def label_future(task: TaskSpec | CompoundTaskSpec, values: np.ndarray, start: int,
                 stride_ns: float | None = None) -> FutureLabel:
    """Label one window from real series, with one row per leaf for a conjunction."""
    stride = task.protocol.stride_ns if stride_ns is None else stride_ns
    horizon = task.horizon_frames
    stop = start + horizon
    if isinstance(task, CompoundTaskSpec):
        leaves = task.leaves
        series = np.asarray(values)
        if (series.ndim != 2 or len(series) != len(leaves)
                or start < task.protocol.history_frames - 1 or stop >= series.shape[1]):
            raise ValueError("conjunction label needs complete prefix and future observables for each leaf")
        if not np.isfinite(series[:, start + 1 - task.protocol.history_frames:stop + 1]).all():
            raise ValueError("conjunction observables must be finite")
        labels = [label_future(leaf, row, start, stride) for leaf, row in zip(leaves, series, strict=True)]
        if not all(label.event for label in labels):
            return FutureLabel(start, horizon, event=False, event_time_ns=horizon * stride, censored=True)
        onset = max(label.event_frame for label in labels)
        return FutureLabel(start, horizon, event=True, event_frame=onset,
                           event_time_ns=(onset - start) * stride, censored=False)
    if start < 0 or stop >= len(values):
        raise ValueError("window does not fit inside the trajectory")
    future = np.asarray(values[start + 1:stop + 1], dtype=float)
    pred = task.prediction
    if pred.type == "path":
        return FutureLabel(start, horizon, values=future)
    if pred.type == "circular_first_passage":
        initial = circular_initial_core(task, values[start + 1 - task.protocol.history_frames:start + 1])
        if initial is None:
            raise ValueError("observed prefix is ineligible for circular first passage")
        previous, run = -1, 0
        for lead, state in enumerate(pred.circular_cores.classify(future), start=1):
            run = run + 1 if state == previous else 1
            previous = state
            if state >= 0 and state != initial and run == task.dwell_frames:
                onset = lead - run + 1
                return FutureLabel(start, horizon, event=True, event_frame=start + onset,
                                   event_time_ns=onset * stride, censored=False)
        return FutureLabel(start, horizon, event=False, event_time_ns=horizon * stride, censored=True)
    states = in_state(future, pred.threshold, pred.direction)
    if pred.type == "threshold":
        return FutureLabel(start, horizon, event=bool(states.any()))
    if pred.type == "occupancy":
        return FutureLabel(start, horizon, occupancy=float(states.mean()),
                           event=bool(states.any()))
    if pred.type == "transition":
        begin = bool(in_state(np.array([values[start]]), pred.threshold, pred.direction)[0])
        return FutureLabel(start, horizon, state_at_start=begin,
                           state_at_end=bool(states[-1]))
    if pred.type == "first_passage":
        dwell = task.dwell_frames
        if dwell > horizon:
            raise ValueError("dwell exceeds horizon")
        for i in range(0, len(states) - dwell + 1):
            if states[i:i + dwell].all():
                frame = start + 1 + i
                return FutureLabel(start, horizon, event=True, event_frame=frame,
                                   event_time_ns=(frame - start) * stride,
                                   censored=False)
        return FutureLabel(start, horizon, event=False, censored=True,
                           event_time_ns=horizon * stride)
    raise ValueError(f"unsupported prediction type {pred.type!r}")
