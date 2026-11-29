"""Physical T16 readout for a simultaneous sustained unfolding event."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


_DIRECTIONS = np.array([-1., 1., 1.])


def _margins(values, thresholds):
    values, thresholds = np.asarray(values, dtype=float), np.asarray(thresholds, dtype=float)
    if (values.ndim < 2 or values.shape[-1] != 3 or thresholds.shape != (3,)
            or not np.isfinite(values).all() or not np.isfinite(thresholds).all()):
        raise ValueError("T16 needs finite Q, reference-normalized Rg and loss of regular structure")
    return (values - thresholds) * _DIRECTIONS


def joint_margin(values, thresholds):
    return _margins(values, thresholds).min(axis=-1)


def eligible(prefix, native_thresholds):
    """Require the whole observed prefix to lie in the native-like start basin."""
    prefix = np.asarray(prefix)
    if prefix.ndim != 2 or not len(prefix):
        raise ValueError("T16 eligibility requires a nonempty physical prefix")
    return bool((_margins(prefix, native_thresholds) < 0).all())


def first_onsets(states, dwell):
    """Return one-based confirmed onset indices, using zero when none are observed."""
    states = np.asarray(states)
    if states.ndim < 1 or states.dtype != np.bool_ or type(dwell) is not int or dwell < 1:
        raise ValueError("T16 onsets require boolean states and a positive dwell count")
    if states.shape[-1] < dwell:
        return np.zeros(states.shape[:-1], dtype=int)
    openings = sliding_window_view(states, dwell, axis=-1).all(axis=-1)
    return np.where(openings.any(axis=-1), openings.argmax(axis=-1) + 1, 0)


def passage_cdf(paths, thresholds, dwell):
    """Read onset probabilities from a generated ensemble of physical trajectories."""
    paths = np.asarray(paths)
    if paths.ndim != 3 or not len(paths) or paths.shape[1] < dwell:
        raise ValueError("T16 readout needs a complete ensemble for the declared dwell")
    lead = first_onsets(joint_margin(paths, thresholds) > 0, dwell)
    grid = np.arange(1, paths.shape[1] - dwell + 2)
    return ((lead[:, None] > 0) & (lead[:, None] <= grid)).mean(axis=0)


def window_outcomes(prefix, future, event_thresholds, native_thresholds, horizon, dwell):
    """Score independent physical truth and expose the last identifiable onset lead."""
    if type(horizon) is not int or type(dwell) is not int or not 1 <= dwell <= horizon:
        raise ValueError("T16 horizon and dwell must be positive counts on the same grid")
    if not eligible(prefix, native_thresholds):
        raise ValueError("T16 future requires an eligible native-like prefix")
    future = np.asarray(future)[:horizon]
    if future.ndim != 2:
        raise ValueError("T16 future requires one trajectory")
    met = _margins(future, event_thresholds) > 0
    onset = int(first_onsets(met.all(-1), dwell))
    components = first_onsets(met.T, dwell)
    available = len(future)
    identifiable = max(0, available - dwell + 1)
    if onset:
        status = "event"
    elif not identifiable:
        status = "insufficient_followup"
    else:
        status = "administrative_censor" if available == horizon else "data_censored"
    return dict(status=status, event_lead=onset or None, available_frames=available,
                identifiable_through=identifiable, components=[int(c) or None for c in components],
                asynchronous=bool(components.all()))
