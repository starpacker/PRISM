"""Evaluator-owned cases and the observed-prefix prediction boundary."""

from dataclasses import dataclass, replace

import numpy as np

from prism.v2.labels import FutureLabel, circular_initial_core, in_state, label_future
from prism.v2.taskspec import TaskSpec


@dataclass(frozen=True)
class BenchmarkCase:
    task: TaskSpec
    prefix: np.ndarray
    label: FutureLabel


def benchmark_case(task: TaskSpec, series: np.ndarray, origin: int) -> BenchmarkCase | None:
    """Cut one complete case; omit first-passage origins already in the event state."""
    stride = task.protocol.stride_ns
    for ns in (task.protocol.observed_history_ns, task.prediction.horizon_ns,
               task.prediction.dwell_ns):
        if not np.isclose(ns / stride, round(ns / stride), rtol=0, atol=1e-9):
            raise ValueError("benchmark durations must align with the scoring grid")
    n_history = task.protocol.history_frames
    series = np.asarray(series, dtype=float)
    if series.ndim != 1 or origin < n_history - 1:
        raise ValueError("benchmark origin requires the declared one-dimensional history")
    if origin + task.horizon_frames >= len(series):
        raise ValueError("benchmark origin requires the complete future window")
    prefix = series[origin - n_history + 1:origin + 1].copy()
    if not np.isfinite(prefix).all():
        raise ValueError("nonfinite observed history")
    pred = task.prediction
    if pred.type == "first_passage" and in_state(prefix[-1:], pred.threshold, pred.direction)[0]:
        return None
    if pred.type == "circular_first_passage" and circular_initial_core(task, prefix) is None:
        return None
    if not np.isfinite(series[origin + 1:origin + task.horizon_frames + 1]).all():
        raise ValueError("nonfinite reference future")
    prefix.flags.writeable = False
    label = label_future(task, series, origin)
    if label.values is not None:
        reference = label.values.copy()
        reference.flags.writeable = False
        label = replace(label, values=reference)
    return BenchmarkCase(task, prefix, label)


def evaluate_case(case: BenchmarkCase, predict, *, survival=None) -> float:
    """The caller's predictor receives a prefix and lead count only."""
    from prism.v2.benchmark_scores import score_paths

    paths = predict(case.prefix, case.task.horizon_frames)
    return score_paths(case.task, paths, case.label, prefix=case.prefix, survival=survival)
