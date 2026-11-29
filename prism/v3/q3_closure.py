"""Probabilistic probes for closure of the registered additive Q3 layout."""

import numpy as np
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor

from prism.v3.q3_partition_memory import initialize, joint_values, validate_counts


def observed_features(total, subgroup, soft, edges, selected, dt, half):
    total, subgroup, soft = map(np.asarray, (total, subgroup, soft))
    validate_counts(total, subgroup, edges, selected)
    values = joint_values(total, subgroup, edges, selected)
    if values.ndim != 3 or soft.shape != values.shape or not np.isfinite(soft).all():
        raise ValueError("Q3 closure needs matching finite hard and soft prefix histories")
    state = initialize(values, dt, half)
    base = np.column_stack((state, np.full(len(state), np.log(edges))))
    return base, values.reshape(len(state), -1), soft.reshape(len(state), -1)


def disjoint_donors(groups, seed):
    """Permute whole prefix summaries across sequence groups without label access."""
    groups = np.asarray(groups)
    labels, counts = np.unique(groups, return_counts=True)
    if len(labels) < 2 or 2 * counts.max() > len(groups):
        raise ValueError("no sequence-disjoint derangement exists")
    rng = np.random.default_rng(seed)
    order = np.concatenate([rng.permutation(np.flatnonzero(groups == label)) for label in rng.permutation(labels)])
    donors = np.empty(len(groups), dtype=int)
    donors[order] = np.roll(order, counts.max())
    if np.any(groups == groups[donors]):
        raise ValueError("negative-control donor overlaps a sequence group")
    return donors


def _cells(base, levels, trends):
    return tuple(np.stack((np.searchsorted(levels, base[:, 2]),
                           np.searchsorted(trends, np.abs(base[:, 2] - base[:, 0])))))


def fit_probe(x, y, calibration_x, calibration_y, *, leaves, seed):
    """Fit forecast means and estimate covariance on a separate training cluster fold."""
    fit_kw = dict(max_iter=120, max_leaf_nodes=leaves, learning_rate=.065, min_samples_leaf=24,
                  l2_regularization=.002, early_stopping=False, random_state=seed)
    change = y - x[:, 2:4]
    models = tuple(HistGradientBoostingRegressor(**fit_kw).fit(x, change[:, j]) for j in range(2))
    mean = calibration_x[:, 2:4] + np.column_stack([m.predict(calibration_x) for m in models])
    residual = calibration_y - mean
    levels = np.unique(np.quantile(calibration_x[:, 2], [.25, .5, .75]))
    trends = np.unique(np.quantile(np.abs(calibration_x[:, 2]-calibration_x[:, 0]), [.33, .67]))
    cells = _cells(calibration_x, levels, trends)
    size = len(levels)+1, len(trends)+1
    covariance = residual.T @ residual / len(residual)
    counts, volume = np.zeros(size), np.zeros((*size, 2, 2))
    np.add.at(counts, cells, 1)
    np.add.at(volume, cells, residual[:, :, None] * residual[:, None, :])
    spread = (volume + 48*covariance) / (counts[..., None, None] + 48)
    return dict(models=models, levels=levels, trends=trends, spread=np.linalg.cholesky(spread + np.eye(2)*1e-9))


def predict_probe(model, x):
    mean = x[:, 2:4] + np.column_stack([m.predict(x) for m in model["models"]])
    return mean, model["spread"][_cells(x, model["levels"], model["trends"])]


def density_scores(target, mean, spread):
    """Score a joint Gaussian in physical q,g units and report marginal calibration."""
    target, mean, spread = map(np.asarray, (target, mean, spread))
    residual = target - mean
    standardized = np.linalg.solve(spread, residual[..., None])[..., 0]
    nll = np.log(2*np.pi) + np.log(np.diagonal(spread, axis1=-2, axis2=-1)).sum(-1)
    nll += .5 * np.square(standardized).sum(-1)
    marginal = residual / np.linalg.norm(spread, axis=-1)
    return dict(nll=nll, squared=np.square(residual), covered90=np.abs(marginal) <= norm.ppf(.95), pit=norm.cdf(marginal))
