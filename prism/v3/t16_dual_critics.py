"""Matched physical transitions and censored onset scores for T16."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _latent(values):
    z = np.array(values, dtype=float, copy=True)
    if (z.shape[-1] != 3 or not np.isfinite(z).all() or np.any(z[..., 1] <= 0)
            or np.any((z[..., (0, 2)] < 0) | (z[..., (0, 2)] > 1))):
        raise ValueError("invalid T16 physical coordinate support")
    z[..., 1] = np.log(z[..., 1])
    return z


def _design(history, static, clock, conditioned):
    q = history[..., -1, :]
    age = np.broadcast_to(np.log1p(clock) / 5., q.shape[:-1])[..., None]
    static = np.broadcast_to(static, (*q.shape[:-1], static.shape[-1]))
    change = np.diff(history, axis=-2).reshape(*q.shape[:-1], 6)
    x = [q, change, static, age]
    if conditioned:
        x.extend([np.square(q), q*age, q*change[..., 3:], q[..., [0]]*q[..., [2]]])
    return np.concatenate(x, axis=-1)


def _cell(q, clock):
    return 3*np.searchsorted([.70, .85], q) + np.searchsorted([20, 80], clock)


def fit_kernel(traces, *, conditioned, ridge=.001, shrink=128.):
    """Fit physical increments on three-frame histories with no task labels."""
    x, y, cells = [], [], []
    for path, static in traces:
        if len(path) <= 3:
            continue
        state = _latent(path)
        inputs = sliding_window_view(state, 3, axis=0)[:-1].swapaxes(-1, -2)
        clock = np.arange(2, len(state)-1)
        x.append(_design(inputs, np.asarray(static, dtype=float), clock, conditioned))
        y.append(state[3:] - state[2:-1])
        cells.append(_cell(state[2:-1, 0], clock))
    x, y, cells = np.concatenate(x), np.concatenate(y), np.concatenate(cells)
    center, spread, offset = x.mean(0), x.std(0).clip(1e-8), y.mean(0)
    design = (x-center)/spread
    fit = np.linalg.solve(design.T@design + len(x)*ridge*np.eye(x.shape[1]), design.T@(y-offset))
    residual = y-offset-design@fit
    covariance = residual.T@residual / len(x) + np.eye(3)*1e-10
    chol = [np.linalg.cholesky(covariance)]*9
    if conditioned:
        for cell in range(9):
            block = residual[cells == cell]
            estimate = (block.T@block + shrink*covariance)/(len(block)+shrink)
            chol[cell] = np.linalg.cholesky(estimate)
    return dict(conditioned=conditioned, center=center.tolist(), spread=spread.tolist(), offset=offset.tolist(),
                coefficients=fit.tolist(), chol=np.asarray(chol).tolist(), transitions=len(x))


def rollout(model, prefix, static, origins, capacities, noise, *, scale, diagonal=False):
    """Generate bounded Q, positive Rg and bounded structure loss on the physical grid."""
    prefix, static, origins, capacities, noise = map(np.asarray, (prefix, static, origins, capacities, noise))
    if (prefix.ndim != 3 or prefix.shape[-2:] != (3, 3) or noise.ndim != 4 or noise.shape[-1] != 3
            or len(noise) != len(prefix) or static.ndim != 2 or len(static) != len(prefix)
            or origins.shape != (len(prefix),) or capacities.shape != (len(prefix), 2)
            or np.any(capacities <= 0) or not np.isfinite(scale) or scale <= 0.):
        raise ValueError("T16 requires aligned three-frame states, physical scales and innovations")
    width, draws, steps, _ = noise.shape
    history = np.broadcast_to(_latent(prefix)[:, None], (width, draws, 3, 3)).copy()
    center, spread, offset, coefficients, chol = (np.asarray(model[k]) for k in (
        "center", "spread", "offset", "coefficients", "chol"))
    if diagonal:
        # Use the marginal standard deviations of the identical full covariance.
        chol = np.sqrt(np.square(chol).sum(-1))[..., None] * np.eye(3)
    paths = np.empty_like(noise, dtype=float)
    cap = capacities[:, None]
    for step in range(steps):
        time = origins[:, None] + step
        level = history[..., -1, :]
        x = (_design(history, static[:, None], time, model["conditioned"])-center)/spread
        residual = np.einsum("...ij,...j->...i", chol[_cell(level[..., 0], time)], noise[:, :, step])
        nxt = level + offset + np.einsum("...i,ij->...j", x, coefficients) + scale*residual
        if not np.isfinite(nxt).all():
            raise FloatingPointError("T16 physical transition produced a nonfinite value")
        counts = np.rint(np.clip(nxt[..., (0, 2)], 0., 1.)*cap)
        nxt[..., (0, 2)] = counts/cap
        nxt[..., 1] = np.clip(nxt[..., 1], np.log(.5), np.log(4.))
        history[..., :2, :] = history[..., 1:, :]
        history[..., -1, :] = nxt
        paths[:, :, step] = nxt
    paths[..., 1] = np.exp(paths[..., 1])
    return paths


def re_pair(paths, rng):
    """Randomly pair entire Rg and structure paths with fixed Q samples per window."""
    paths = np.asarray(paths)
    if paths.ndim != 4 or paths.shape[-1] != 3:
        raise ValueError("T16 re-pairing requires window, draw, time and physical-variable axes")
    result = paths.copy()
    for coordinate in (1, 2):
        ids = rng.permuted(np.broadcast_to(np.arange(paths.shape[1]), paths.shape[:2]), axis=1)
        result[..., coordinate] = paths[np.arange(len(paths))[:, None], ids, :, coordinate]
    return result


def onset_loss(cdf, event_lead, last_identifiable):
    """Average original onset CDF error only where the event indicator is known."""
    cdf = np.asarray(cdf, dtype=float)
    if (cdf.ndim != 1 or not np.isfinite(cdf).all() or np.any((cdf < 0.) | (cdf > 1.))
            or np.any(np.diff(cdf) < 0.) or not 1 <= last_identifiable <= len(cdf)
            or (event_lead is not None and not 1 <= event_lead <= last_identifiable)):
        raise ValueError("invalid T16 event CDF or censored follow-up")
    take = len(cdf) if event_lead is not None else last_identifiable
    onset = len(cdf)+1 if event_lead is None else event_lead
    return float(np.mean(np.square(cdf[:take]-(np.arange(1, take+1) >= onset))))
