"""Unsupervised one-coordinate projections of aligned physical candidates."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh


METHODS = ("pca", "tica", "vamp")


def _standardize(names, values, slots, mean, scale):
    values = np.asarray(values, dtype=float)
    if values.ndim < 2 or values.shape[-1] != len(names) or len(set(names)) != len(names):
        raise ValueError("each context column needs a unique name and consistent shape")
    if not np.isfinite(values).all():
        raise ValueError("context values must be finite")
    column = {name: i for i, name in enumerate(names)}
    result = np.zeros((*values.shape[:-1], len(slots)))
    for i, name in enumerate(slots):
        if name in column:
            result[..., i] = (values[..., column[name]] - mean[i]) / scale[i]
    return result


@dataclass(frozen=True)
class LinearContextProjection:
    names: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    directions: dict[str, np.ndarray]
    training_lag_pairs: int

    def project(self, names, values):
        standardized = _standardize(names, values, self.names, self.mean, self.scale)
        return standardized @ np.column_stack([self.directions[name] for name in METHODS])


def fit_linear_context(traces, *, lag, ridge=1e-6):
    """Fit each basis on training traces, measuring lag pairs within each trace."""
    traces = [(tuple(names), np.asarray(values, dtype=float)) for names, values in traces]
    if lag < 1 or not np.isfinite(ridge) or ridge <= 0 or not traces:
        raise ValueError("positive lag, regularization and training traces are required")
    slots = tuple(sorted({name for names, _ in traces for name in names}))
    if not slots:
        raise ValueError("training traces need context variables")
    for names, values in traces:
        if (values.ndim != 2 or len(values) <= lag or values.shape[1] != len(names)
                or len(set(names)) != len(names) or not np.isfinite(values).all()):
            raise ValueError("training context traces must be finite named histories longer than the lag")
    column = {name: i for i, name in enumerate(slots)}
    count, total, sum_sq = (np.zeros(len(slots)) for _ in range(3))
    for names, values in traces:
        idx = [column[name] for name in names]
        count[idx] += len(values)
        total[idx] += values.sum(axis=0)
        sum_sq[idx] += (values**2).sum(axis=0)
    mean = total / count
    scale = np.sqrt(np.maximum(sum_sq / count - mean**2, 1e-12))
    standard = [_standardize(names, values, slots, mean, scale) for names, values in traces]
    all_frames = np.concatenate(standard)
    left = np.concatenate([z[:-lag] for z in standard])
    right = np.concatenate([z[lag:] for z in standard])
    regularizer = ridge * np.eye(len(slots))
    c00 = left.T @ left / len(left) + regularizer
    c11 = right.T @ right / len(left) + regularizer
    c01 = left.T @ right / len(left)
    _, pca = eigh(all_frames.T @ all_frames / len(all_frames))
    _, tica = eigh((c01 + c01.T) / 2, (c00 + c11) / 2)

    def inverse_sqrt(covariance):
        eigenvalues, vectors = eigh(covariance)
        return (vectors / np.sqrt(eigenvalues)) @ vectors.T

    inverse_left = inverse_sqrt(c00)
    u, _, _ = np.linalg.svd(inverse_left @ c01 @ inverse_sqrt(c11))
    directions = dict(pca=pca[:, -1], tica=tica[:, -1], vamp=inverse_left @ u[:, 0])
    directions = {name: vector * np.sign(vector[np.abs(vector).argmax()]) for name, vector in directions.items()}
    return LinearContextProjection(slots, mean, scale, directions, len(left))
