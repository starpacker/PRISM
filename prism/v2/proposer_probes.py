"""Temporally held-out probes for physical representations."""

import numpy as np


def _design(features):
    return np.concatenate((np.ones((*features.shape[:-1], 1)), features), axis=-1)


def ridge_prediction(x_train, y_train, x_score, *, ridge=.02):
    """Batched train-only standardization and ridge with an unpenalized intercept."""
    center = x_train.mean(axis=1, keepdims=True)
    scale = x_train.std(axis=1, keepdims=True)
    scale = np.where(scale > 1e-8, scale, 1.)
    x = _design((x_train - center) / scale)
    v = _design((x_score - center) / scale)
    regularizer = ridge * x.shape[1] * np.eye(x.shape[-1])
    regularizer[0, 0] = 0.
    gram = x.transpose(0, 2, 1) @ x + regularizer
    coef = np.linalg.solve(gram, x.transpose(0, 2, 1) @ y_train)
    return x @ coef, v @ coef


def lag_features(encoded, indices, lags=(0, 1, 2)):
    return np.concatenate([encoded[:, indices - lag, :] for lag in lags], axis=-1)


def closure_gain(encoded, dimensions, train, held, context):
    """Signed held-out Gaussian NLL improvement from additional measured state."""
    train, held = np.asarray(train), np.asarray(held)
    if not len(train) or not len(held) or train[-1] + 1 >= held[0] - 2 or train[0] < 2:
        raise ValueError("closure probes require distinct chronological blocks")
    y_train, y_held = encoded[:, train + 1], encoded[:, held + 1]
    own_train, own_held = lag_features(encoded, train), lag_features(encoded, held)
    wider = np.zeros_like(encoded[:, :, :1])
    full = np.broadcast_to(wider, (len(encoded), encoded.shape[1], 2*len(context))).copy()
    for j, source in enumerate(context):
        for i in range(len(encoded)):
            if i != source:
                full[i, :, 2*j:2*j+2] = encoded[source]

    def risk(x_train, x_held):
        fitted, predicted = ridge_prediction(x_train, y_train, x_held)
        variance = np.maximum(np.mean((y_train - fitted)**2, axis=1), 1e-6)
        per_dim = .5*(np.log(variance) + np.mean((y_held - predicted)**2, axis=1) / variance)
        mask = np.arange(encoded.shape[-1])[None, :] < np.asarray(dimensions)[:, None]
        return np.sum(np.where(mask, per_dim, 0.), axis=1) / np.asarray(dimensions)

    base = risk(own_train, own_held)
    extended = risk(np.concatenate((own_train, full[:, train]), axis=-1),
                    np.concatenate((own_held, full[:, held]), axis=-1))
    return base - extended


def task_risk(encoded, target, train, held, response_train, response_held, *, event):
    """Score exact-geometry reconstruction and future-task probes at fixed history."""
    if len(train) < 8 or len(held) < 8 or train[-1] + 50 >= held[0] - 2:
        raise ValueError("task probe needs disjoint data and complete histories and futures")
    n_candidates = len(encoded)
    geom_train = np.broadcast_to(target[train], (n_candidates, len(train), target.shape[-1]))
    variance = max(float(np.sum(np.var(target[train], axis=0))), 1e-6)
    current_fit = ridge_prediction(encoded[:, train], geom_train, encoded[:, held])[1]
    reconstruction = np.mean(np.sum((current_fit - target[held])**2, axis=-1), axis=-1) / variance

    response_train = np.broadcast_to(response_train, (n_candidates, *response_train.shape))
    forecast = ridge_prediction(lag_features(encoded, train), response_train, lag_features(encoded, held))[1]
    if event:
        risk = np.mean((np.clip(forecast, 0., 1.) - response_held)**2, axis=(1, 2))
    else:
        channels = target.shape[-1]
        risk = np.sum(np.mean((forecast - response_held)**2, axis=1), axis=-1)
        risk /= variance * (response_held.shape[-1] / channels)
    return reconstruction, risk
