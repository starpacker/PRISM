"""Physical interventions on the contact subgroup, with no extra dynamic state."""

import numpy as np


def adjust_partition(model, *, damping, noise):
    """Scale subgroup restoring drift and its independent Cholesky innovation."""
    if not (np.isfinite(damping) and damping > 0 and np.isfinite(noise) and 0 <= noise <= 1):
        raise ValueError("damping must be positive and independent noise must be in [0, 1]")
    coefficients = np.array(model["coef"], dtype=float)
    offset = np.array(model["offset"], dtype=float)
    spread = np.array(model["conditional_noise"], dtype=float)
    coefficients[:, 1] *= damping
    offset[1] *= damping
    # The (1,0) term is the shared physical innovation. Keep it and the aggregate
    # diagonal (0,0) fixed to preserve instantaneous aggregate variance and covariance.
    spread[..., 1, 1] *= noise
    return model | dict(coef=coefficients.tolist(), offset=offset.tolist(), conditional_noise=spread.tolist())
