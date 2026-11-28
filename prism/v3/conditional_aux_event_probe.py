"""Features for an R1-only representation critic on fixed-target T03 layouts."""

import numpy as np

from prism.v2.relational_dynamics import KINDS, chart
from prism.v3.conditional_auxiliary import encode


def event_features(kinds, retained, initial_basin):
    """Encode three fixed lags and at most one extra retained physical sample."""
    if not kinds or kinds[0] != "torsion" or len(kinds) != len(retained):
        raise ValueError("T03 retention must start with the target torsion")
    slots = tuple(np.asarray(row, dtype=float) for row in retained)
    if any(row.ndim != 1 or not np.isfinite(row).all() for row in slots):
        raise ValueError("invalid retained samples")
    len_slots = tuple(len(row) for row in slots)
    if len_slots not in ((3,), (4,), (3, 1)) or initial_basin not in (0, 1, 2):
        raise ValueError("invalid retained samples or known initial core")
    if len_slots == (3, 1):
        kind = kinds[1]
        value = slots[1][0]
    elif len_slots == (4,):
        kind, value = "torsion", slots[0][0]
    else:
        kind, value = None, None
    if kind is None:
        extra = [0., 0.]
    elif kind == "torsion":
        extra = encode(kind, value)
    else:
        extra = [np.tanh(chart(kind, value)), 0.]
    return np.r_[encode("torsion", slots[0][-3:]).ravel(), extra,
                 [kind == v for v in KINDS], np.arange(3) == initial_basin]
