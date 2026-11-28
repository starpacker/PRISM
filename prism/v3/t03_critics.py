"""Matched three-sample scalar dynamics and proper scores for native ATLAS T03."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import LogisticRegression

from prism.v2.dynamics import TokenDynamics
from prism.v2.relational_dynamics import KINDS, chart, inverse, local_features, wrap
from prism.v2.taskspec import CircularCores

CORES = CircularCores(tuple(np.deg2rad([-60., 60., 180.])), np.pi / 4, 2)
HISTORY = 3
HORIZON = 50


def encode(kind, values, reference):
    relative = chart(kind, values) - chart(kind, reference)
    if kind == "torsion":
        return np.stack((np.sin(relative), np.cos(relative)), axis=-1)
    return relative[..., None]


def fit_var(kind, traces, stride):
    """Fit operand-specific linear stochastic dynamics from complete R1 series."""
    windows = [
        sliding_window_view(encode(kind, values, reference), HISTORY + 1, axis=0)
        .transpose(0, 2, 1)[::stride]
        for values, reference in traces
    ]
    pooled = np.concatenate(windows)
    return TokenDynamics.fit(pooled[:, :-1], pooled[:, -1:], ridge=1e-4)


def predict_var(kind, model, history, reference, noise):
    """Carry three physical scalars; circular encodings are transient each step."""
    samples, steps, _ = noise.shape
    ensemble = np.broadcast_to(history, (samples, HISTORY)).copy()
    paths = np.empty((samples, steps))
    anchor = chart(kind, reference)
    for lead in range(steps):
        following = model.step_with_innovation(encode(kind, ensemble, reference), noise[:, lead])
        if kind == "torsion":
            next_value = wrap(np.arctan2(following[:, 0], following[:, 1]) + anchor)
        else:
            next_value = inverse(kind, following[:, 0] + anchor)
        ensemble[:, :-1] = ensemble[:, 1:]
        ensemble[:, -1] = next_value
        paths[:, lead] = next_value
    return paths


def _bin(values, edges):
    return np.searchsorted(edges[1:-1], values, side="right")


def _trend(delta, tolerance):
    return 1 + (delta > tolerance).astype(int) - (delta < -tolerance).astype(int)


def fit_specialist(kind, traces, bins=32):
    """Fit a conditional chart transition table for a non-circular operator."""
    relative = [chart(kind, values) - chart(kind, reference) for values, reference in traces]
    edges = np.unique(np.quantile(np.concatenate(relative), np.linspace(0, 1, bins + 1)))
    count = len(edges) - 1
    if count < 2:
        raise ValueError(f"insufficient {kind} transition support")
    tolerance = float(np.median(np.diff(edges))) / 2
    counts = np.zeros((3, count, count), dtype=np.int64)
    for values in relative:
        states = _bin(values, edges)
        trend = _trend(values[1:-1] - values[:-2], tolerance)
        np.add.at(counts, (trend, states[1:-1], states[2:]), 1)
    marginal = counts.sum(axis=0) + np.eye(count)
    marginal /= marginal.sum(axis=-1, keepdims=True)
    conditional = counts + 16 * marginal[None]
    conditional /= conditional.sum(axis=-1, keepdims=True)
    cdf = np.cumsum(conditional, axis=-1)
    cdf[..., -1] = 1.
    return dict(edges=edges.tolist(), tolerance=tolerance, cdf=cdf.tolist(), transitions=int(counts.sum()))


def specialist_paths(kind, model, history, reference, draws):
    """Free sample of non-circular paths on the operator's physical support."""
    edges = np.asarray(model["edges"])
    transitions = np.asarray(model["cdf"])
    samples, steps, _ = draws.shape
    anchor = chart(kind, reference)
    old, current = chart(kind, history[-2:]) - anchor
    paths = np.empty((samples, steps))
    for lead in range(steps):
        trend = _trend(current - old, model.get("tolerance", 0.))
        cdf = transitions[trend, _bin(current, edges)]
        chosen = (draws[:, lead, 0, None] > cdf).sum(axis=-1)
        old, current = current, edges[chosen] + np.diff(edges)[chosen] * draws[:, lead, 1]
        paths[:, lead] = inverse(kind, current + anchor)
    return paths


def representation_features(kind, history, reference, target_reference, basin):
    """Known readout state, static angles and exactly three retained samples."""
    initial = np.asarray(history)
    if initial.shape != (HISTORY,):
        raise ValueError("the representation critic requires three retained samples")
    h = chart(kind, initial)
    origin = chart(kind, reference)
    encoded = encode(kind, initial, reference)
    if kind != "torsion":
        encoded = np.column_stack((np.tanh(encoded[:, 0]), np.zeros(HISTORY)))
    return np.r_[
        encoded.ravel(), local_features(kind, h, origin)[1:],
        np.sin(target_reference), np.cos(target_reference),
        np.arange(3) == basin, np.arange(len(KINDS)) == KINDS.index(kind),
    ]


def fit_probe(features, onsets):
    """Regularized multinomial arrival-time model; class 50 encodes censoring."""
    model = LogisticRegression(C=.1, max_iter=1000, tol=1e-5, solver="lbfgs")
    model.fit(features, onsets)
    return dict(coef=model.coef_.tolist(), intercept=model.intercept_.tolist(),
                classes=model.classes_.tolist(), iterations=model.n_iter_.tolist())


def predict_probe(model, features):
    features = np.asarray(features)
    logits = features @ np.asarray(model["coef"]).T + np.asarray(model["intercept"])
    logit_shifted = logits - logits.max(axis=-1, keepdims=True)
    probability = np.exp(logit_shifted)
    probability /= probability.sum(axis=-1, keepdims=True)
    classes = np.asarray(model["classes"])
    return (probability @ (classes[:, None] <= np.arange(1, HORIZON))).clip(0., 1.)


def forecast_cdf(paths, basin):
    """Read a first onset confirmed by two generated samples in a new core."""
    states = CORES.classify(paths)
    entered = (states[:, :-1] >= 0) & (states[:, :-1] != basin) & (states[:, :-1] == states[:, 1:])
    return np.logical_or.accumulate(entered, axis=-1).mean(axis=0)


def scored_cdf(cdf, onset):
    probabilities = np.asarray(cdf, dtype=float)
    if (probabilities.ndim != 2 or probabilities.shape[-1] != HORIZON - 1
            or not np.isfinite(probabilities).all() or np.any(np.diff(probabilities, axis=-1) < -1e-12)
            or np.any((probabilities < 0) | (probabilities > 1))):
        raise ValueError("invalid T03 onset CDF")
    label = np.arange(1, HORIZON) >= (onset if onset is not None else HORIZON)
    return np.mean((probabilities - label) ** 2, axis=-1)


def path_summary(angles):
    """Summaries of the same generated χ1 paths used by the task readout."""
    states = CORES.classify(angles)
    return dict(
        core_occupancy=[float(np.mean(states == state)) for state in (-1, 0, 1, 2)],
        core_transition_fraction=float(np.mean(states[:, 1:] != states[:, :-1])),
        mean_abs_circular_step=float(np.abs(wrap(np.diff(angles, axis=-1))).mean()),
    )
