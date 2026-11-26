"""Auditable geometric state visits on a saved trajectory grid."""
import numpy as np


def sustained_visits(states, timestamps, state, dwell_ns):
    states = np.asarray(states)
    timestamps = np.asarray(timestamps)
    if (states.ndim != 1 or states.shape != timestamps.shape or len(states) == 0
            or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0)
            or not np.isfinite(dwell_ns) or dwell_ns < 0):
        raise ValueError("expected increasing finite timestamps and nonnegative dwell")
    mask = states == state
    cuts = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [{"enter_ns": float(timestamps[lo]), "last_observed_ns": float(timestamps[hi-1]),
             "duration_ns": float(timestamps[hi-1] - timestamps[lo]), "right_censored": bool(hi == len(mask)),
             "left_censored": bool(lo == 0)}
            for lo, hi in zip(cuts[::2], cuts[1::2], strict=True)
            if timestamps[hi-1] - timestamps[lo] >= dwell_ns - 1e-9]
