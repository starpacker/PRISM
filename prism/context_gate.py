"""Cross-replica selection of optional geometry beyond an endpoint-history core."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve

from prism.context import partial_scores


def design_fit(x):
    return x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)


def ridge_model(x, y, penalty):
    matrix = x.T @ x / len(x) + penalty * np.eye(x.shape[1])
    return solve(matrix, (x.T @ y) / len(x), assume_a="pos")


@dataclass(frozen=True)
class ResidualForecast:
    control_mean: np.ndarray
    control_sd: np.ndarray
    target_mean: float
    core: np.ndarray
    residues: tuple[int, ...]
    spatial_mean: np.ndarray
    spatial_sd: np.ndarray
    residualizer: np.ndarray
    weights: np.ndarray
    strength: float

    @classmethod
    def fit(cls, x, spatial, y, indices, strength, ridge):
        x_mean, x_std = design_fit(x)
        x = (x - x_mean) / x_std
        y_mean = y.mean()
        core = ridge_model(x, y - y_mean, ridge)
        descriptors = spatial[:, indices].reshape(len(x), -1)
        f_mean, f_std = design_fit(descriptors)
        z = (descriptors - f_mean) / f_std
        remove = ridge_model(x, z, ridge)
        z = z - x @ remove
        weights = ridge_model(z, y - y_mean - x @ core, ridge)
        return cls(x_mean, x_std, float(y_mean), core, tuple(map(int, indices)), f_mean, f_std,
                   remove, weights, strength)

    def predict(self, x, spatial):
        normalized = (x - self.control_mean) / self.control_sd
        selected = spatial[:, self.residues].reshape(len(x), -1)
        residual = (selected - self.spatial_mean) / self.spatial_sd - normalized @ self.residualizer
        return self.target_mean + normalized @ self.core + self.strength * (residual @ self.weights)


def proposed_residues(arrays, eligible, static_distances, size, proposal):
    x, f, y = arrays
    if proposal == "near":
        importance = -static_distances
    elif proposal == "far":
        importance = static_distances
    elif proposal == "residual":
        importance = partial_scores(x, f.reshape(len(x), -1), y).reshape(-1, 2).max(axis=1)
    else:
        raise ValueError(f"unknown proposal: {proposal}")
    return eligible[np.argsort(-importance[eligible], kind="stable")[:size]]


def choose_context(replica_arrays, eligible, static_distances, size, strengths, ridge, min_gain):
    """Select context on held-out training replicas. Zero gain retains the temporal core."""
    proposals = ("near", "far", "residual")
    validation = {(name, strength): [] for name in proposals for strength in strengths}
    core_scores = []
    for fit, hold in (replica_arrays, replica_arrays[::-1]):
        x, f, y = fit
        z, features, future = hold
        scale = max(float(y.std()), 1e-6)
        for name in proposals:
            residues = proposed_residues(fit, eligible, static_distances, size, name)
            model = ResidualForecast.fit(x, f, y, residues, 1., ridge)
            core_prediction = model.target_mean + ((z - model.control_mean) / model.control_sd) @ model.core
            correction = model.predict(z, features) - core_prediction
            if name == proposals[0]:
                core_scores.append(np.mean(((future - core_prediction) / scale)**2))
            for strength in strengths:
                validation[name, strength].append(np.mean(((future - core_prediction - strength*correction) / scale)**2))
    core = float(np.mean(core_scores))
    scores = {candidate: float(np.mean(values)) for candidate, values in validation.items()}
    best = min(scores, key=scores.__getitem__)
    if scores[best] >= (1. - min_gain) * core:
        return ("core", 0.), core, scores
    return best, core, scores
