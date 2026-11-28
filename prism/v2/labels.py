"""Independent future-label computation.

Labels are always computed from the real trajectory with a stride taken from
the data, never from model output.  Every prediction type returns the amount of
information a model cannot see at the decision time (the future window), plus
an explicit censoring flag for first-passage events.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from prism.v2.taskspec import TaskSpec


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


def candidate_starts(n_frames: int, task: TaskSpec) -> range:
    """Starts with a full observed-history prefix and a full future window."""
    history = task.protocol.history_frames
    horizon = task.horizon_frames
    first = max(history - 1, 0)
    last = n_frames - horizon          # inclusive start must satisfy s+horizon < n_frames
    return range(first, max(first, last))


def label_future(task: TaskSpec, values: np.ndarray, start: int,
                 stride_ns: float | None = None) -> FutureLabel:
    """Compute the label for one window.  ``values`` is the full observable series."""
    stride = task.protocol.stride_ns if stride_ns is None else stride_ns
    horizon = task.horizon_frames
    stop = start + horizon
    if start < 0 or stop >= len(values):
        raise ValueError("window does not fit inside the trajectory")
    future = np.asarray(values[start + 1:stop + 1], dtype=float)
    pred = task.prediction
    if pred.type == "path":
        return FutureLabel(start, horizon, values=future)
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