"""VAR transitions with exactly one persistent scalar per physical observation."""

import numpy as np

from prism.v2.relational_dynamics import inverse
from prism.v3.mixed_history_var import _encoded


def generate_pool_angles(model, observed, innovations):
    """Propagate a pooled angular VAR without persisting the sin/cos radius."""
    noise, observed = np.asarray(innovations, dtype=float), np.asarray(observed, dtype=float)
    if (noise.ndim != 4 or noise.shape[-1] != 2 or min(noise.shape) < 1
            or observed.shape != (noise.shape[0], model.history)
            or not np.isfinite(noise).all() or not np.isfinite(observed).all()):
        raise ValueError("invalid noise or scalar angular histories")
    batch, paths, steps, _ = noise.shape
    queue = np.repeat(observed[:, None], paths, axis=1).reshape(-1, model.history)
    result = np.empty((batch, paths, steps))
    for t in range(steps):
        polar = np.stack((np.sin(queue), np.cos(queue)), axis=-1)
        next_vec = model.step_with_innovation(polar, noise[:, :, t].reshape(-1, 2))
        angle = np.arctan2(next_vec[:, 0], next_vec[:, 1])
        queue[:, :-1] = queue[:, 1:]
        queue[:, -1] = angle
        result[:, :, t] = angle.reshape(batch, paths)
    return result


def generate_scalar_mixed(model, histories, innovations):
    """Replay the mixed VAR with transient features computed from physical scalar queues."""
    noise = np.asarray(innovations, dtype=float)
    if (noise.ndim != 4 or noise.shape[-1] != len(model.offset) or min(noise.shape) < 1
            or not np.isfinite(noise).all()):
        raise ValueError("invalid mixed VAR innovations")
    batch, draws, steps, _ = noise.shape
    physical = [np.asarray(x, dtype=float) for x in histories]
    if any(p.shape != (batch, h) for p, h in zip(physical, model.lengths, strict=True)):
        raise ValueError("invalid mixed VAR physical histories")
    queue = [np.repeat(p[:, None], draws, axis=1) for p in physical]
    result = np.empty((batch, draws, steps, len(queue)))
    for t in range(steps):
        features = np.concatenate([_encoded(k, p).reshape(batch, draws, -1)
                                   for k, p in zip(model.kinds, queue, strict=True)], axis=-1)
        nxt = model.offset + ((features - model.center) / model.scale) @ model.coefficients
        nxt += noise[:, :, t] @ model.factor.T
        col = 0
        for j, (kind, row) in enumerate(zip(model.kinds, queue, strict=True)):
            if kind == "torsion":
                value = np.arctan2(nxt[..., col], nxt[..., col+1])
                col += 2
            else:
                limits = (model.offset[col]-10., model.offset[col]+10.) if kind in ("distance", "gyration") else (-16., 16.)
                value = inverse(kind, np.clip(nxt[..., col], *limits))
                col += 1
            row[..., :-1] = row[..., 1:]
            row[..., -1] = value
            result[:, :, t, j] = value
    return result
