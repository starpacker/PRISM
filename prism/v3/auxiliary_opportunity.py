"""Time-separated, equal-storage diagnostics for auxiliary layouts."""

import numpy as np

from prism.v2.proposer_probes import ridge_prediction
from prism.v3.conditional_auxiliary import encode


def blocks(config, *, history, horizon, frames):
    """Split complete observed+future intervals before applying risk eligibility."""
    result = {}
    last_future = -1
    for name in ("fit", "select", "held"):
        origins = np.arange(*config[name])
        if not len(origins) or origins[-1] + horizon >= frames:
            raise ValueError(f"incomplete {name} time block")
        if origins[0] - history + 1 <= last_future:
            raise ValueError(f"observation and future intervals overlap at {name}")
        result[name] = origins
        last_future = origins[-1] + horizon
    return result


def shortlist(risk, kinds, per_operator):
    kinds = np.asarray(kinds)
    winners = []
    for kind in np.unique(kinds):
        indices = np.flatnonzero((kinds == kind) & np.isfinite(risk))
        leaders = indices[np.argsort(risk[indices], kind="stable")[:per_operator]]
        winners.extend(leaders.tolist())
    return tuple(sorted(winners))


def _features(series, layouts, fit, score):
    def histories(origins):
        return np.stack([np.concatenate([series[index, origins[:, None] - np.arange(length - 1, -1, -1)]
                                         .reshape(len(origins), -1) for index, length in layout], axis=1)
                         for layout in layouts])

    a, b = histories(fit), histories(score)
    mean = a.mean(axis=1, keepdims=True)
    scale = a.std(axis=1, keepdims=True)
    scale = np.where(scale > 1e-7, scale, 1.)
    row, col = np.triu_indices(a.shape[-1])

    def with_interactions(values):
        z = np.clip((values - mean) / scale, -8., 8.)
        return np.concatenate((z, z[..., row] * z[..., col]), axis=-1)

    return with_interactions(a), with_interactions(b)


def _continuous_risk(family, current, current_fit, fitted, forecast, response, truth, draws):
    # Use the same temporal residual indices for every fitted layout.
    idx = np.rint(np.linspace(0, fitted.shape[1] - 1, draws)).astype(int)
    if family == "T02":
        angle = lambda sin_cos: np.arctan2(*np.moveaxis(sin_cos.reshape(*sin_cos.shape[:2], -1, 2), -1, 0))
        residual = response[None, idx] - current_fit[None, idx] - angle(fitted[:, idx])
        center = angle(forecast) + current
        samples = center[:, :, None] + residual[:, None]
        error = 2 * np.abs(np.sin((samples - truth[None, :, None]) / 2)).mean(axis=(2, 3))
        spread = np.abs(np.sin((residual[:, :, None] - residual[:, None, :]) / 2)).mean(axis=(1, 2, 3))
        return error - spread[:, None]

    residual = response[None, idx] - current_fit[None, idx] - fitted[:, idx]
    samples = np.maximum((forecast + current)[:, :, None] + residual[:, None], 0.)
    error = np.abs(samples - truth[None, :, None]).mean(axis=(2, 3))
    order = 2 * np.arange(draws) - draws + 1
    spread = (np.sort(samples, axis=2) * order[None, None, :, None]).sum(axis=2).mean(axis=2) / draws**2
    return error - spread


def probe_risks(series, kinds, layouts, fit, score, yfit, truth, family, *, draws, ridge=.15):
    """Per-origin native score of one fixed-capacity, non-rollout representation probe."""
    if family not in {"T01", "T02", "T03", "T04", "T11"}:
        raise ValueError("unregistered task score")
    if len({sum(length for _, length in layout) for layout in layouts}) != 1:
        raise ValueError("batched layouts require equal scalar budgets")
    encoded = np.stack([encode(kind, trace) for kind, trace in zip(kinds, series, strict=True)])
    target_fit = series[0, fit, None]
    event = family not in {"T01", "T02"}
    response = yfit if event else yfit - target_fit
    if family == "T02":
        response = encode("torsion", response).reshape(len(fit), -1)

    result = []
    for offset in range(0, len(layouts), 32):
        batch = layouts[offset:offset + 32]
        a, b = _features(encoded, batch, fit, score)
        y = np.broadcast_to(response, (len(batch), *response.shape))
        fitted, forecast = ridge_prediction(a, y, b, ridge=ridge)
        if event:
            probabilities = np.maximum.accumulate(np.clip(forecast, 0., 1.), axis=-1)
            risk = ((probabilities - truth)**2).mean(axis=-1)
        else:
            risk = _continuous_risk(family, series[0, score, None], target_fit, fitted, forecast, yfit, truth, draws)
        result.append(risk)
    return np.concatenate(result)
