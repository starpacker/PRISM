"""Balanced edge exchanges on the exact Q3 contact graph."""

import numpy as np


def balanced_exchange(present, members=None):
    """Count simultaneous births and deaths of contacts across each observed interval."""
    present = np.asarray(present)
    if present.ndim < 2 or present.dtype != np.bool_ or not present.shape[-1]:
        raise ValueError("contact exchange requires a boolean time-by-edge observation")
    if members is not None:
        members = np.asarray(members)
        if (members.ndim != 1 or members.dtype.kind not in "iu" or not len(members)
                or np.any((members < 0) | (members >= present.shape[-1]))
                or len(np.unique(members)) != len(members)):
            raise ValueError("contact exchange requires a nonempty distinct edge support")
        present = present[..., members]
    before, after = present[..., :-1, :], present[..., 1:, :]
    formed = np.count_nonzero(~before & after, axis=-1)
    broken = np.count_nonzero(before & ~after, axis=-1)
    return np.minimum(formed, broken)
