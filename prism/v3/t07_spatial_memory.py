"""Position and residue correspondence within a fixed DSSP loss region."""

import numpy as np


ROLES = ("tip_loss", "contiguous_loss", "loss_polarity", "retained_loss")


def spatial_layout(size, *, seed):
    if size < 3:
        raise ValueError("regional topology requires at least three residues")
    width = max(1, size // 4)
    tips = [*range(width), *range(size-width, size)]
    center = (size - len(tips)) // 2
    interior = list(range(center, center + len(tips)))
    order = np.random.default_rng(seed).permutation(size)
    if np.array_equal(order, np.arange(size)):
        order = np.roll(order, 1)
    return dict(tips=tips, interior=interior, order=order.tolist(), correspondence=np.roll(np.arange(size), -1).tolist())


def _longest_fraction(loss):
    run = np.zeros(loss.shape[:-1], dtype=int)
    best = np.zeros_like(run)
    for occupied in np.moveaxis(loss, -1, 0):
        run = (run + 1) * occupied
        best = np.maximum(best, run)
    return best / loss.shape[-1]


def spatial_signals(loss, layout):
    """Extract scalar histories, paired with supports preserving each frame's total loss."""
    if loss.ndim != 3 or loss.shape[1] != 3 or loss.shape[-1] < 3 or loss.dtype != np.bool_:
        raise ValueError("expected boolean losses for three authorized frames and at least three residues")
    size = loss.shape[-1]
    directional = np.linspace(-1., 1., size)
    ordered = loss[..., layout["order"]]
    scores = []
    for spatial, support, tracked in ((loss, layout["tips"], loss), (ordered, layout["interior"],
                                                                     loss[..., layout["correspondence"]])):
        retained = np.zeros(loss.shape[:-1])
        retained[:, 1:] = (loss[:, :-1] & tracked[:, 1:]).mean(axis=-1)
        scores.append(np.stack((loss[..., support].mean(axis=-1), _longest_fraction(spatial),
                                (spatial * directional).mean(axis=-1), retained), axis=1))
    return tuple(scores)
