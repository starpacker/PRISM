"""Executable landmark triangles and pooled physical predictors for T01."""

import numpy as np

from prism.v2.relational_dynamics import chart
from prism.v3.mixed_history_var import MixedHistoryVAR


def choose_landmarks(xyz, endpoints, separation=4):
    """Select a midpoint landmark and a geometrically matched alternate C-alpha."""
    xyz = np.asarray(xyz, dtype=float)
    a, b = endpoints
    index = np.arange(len(xyz))
    eligible = index[(abs(index-a) >= separation) & (abs(index-b) >= separation)]
    if not len(eligible):
        raise ValueError("no landmark distinct from both endpoint neighborhoods")
    midpoint = (xyz[a]+xyz[b])/2
    chosen = eligible[np.argmin(np.linalg.norm(xyz[eligible]-midpoint, axis=-1))]
    candidates = eligible[abs(eligible-chosen) >= separation]
    if not len(candidates):
        raise ValueError("no matched control landmark separated from the selected support")
    radial = np.linalg.norm(xyz[:, None] - xyz[[a, b]], axis=-1)
    swap = candidates[np.argmin(np.square(radial[candidates]-radial[chosen]).sum(-1))]
    return int(chosen), int(swap)


def triangle_coordinates(lengths):
    """Return target length, normalized shape excess and normalized asymmetry."""
    lengths = np.asarray(lengths, dtype=float)
    target, left, right = np.moveaxis(lengths, -1, 0)
    if (not np.isfinite(lengths).all() or np.any(target <= 0) or np.any(lengths < 0)
            or np.any(left+right < target-1e-10) or np.any(abs(left-right) > target+1e-10)):
        raise ValueError("invalid Euclidean triangle lengths")
    excess = np.maximum(0., (left+right)/target-1.)
    asymmetry = np.clip(.5*(1.+(left-right)/target), 0., 1.)
    return np.stack((target, excess, asymmetry), axis=-1)


def triangle_lengths(coordinates):
    """Recover physical spoke lengths satisfying the triangle inequality."""
    coordinates = np.asarray(coordinates, dtype=float)
    target, excess, asymmetry = np.moveaxis(coordinates, -1, 0)
    if (not np.isfinite(coordinates).all() or np.any(target <= 0) or np.any(excess < 0)
            or np.any((asymmetry < 0) | (asymmetry > 1))):
        raise ValueError("invalid normalized triangle coordinates")
    return np.stack((target, target*(.5*excess+asymmetry), target*(.5*excess+1.-asymmetry)), axis=-1)


def _fit_regression(features, response, ridge):
    center = features.mean(0)
    scale = np.maximum(features.std(0), 1e-7)
    offset = response.mean(0)
    x = (features-center)/scale
    coef = np.linalg.solve(x.T@x + ridge*len(x)*np.eye(x.shape[1]), x.T@(response-offset))
    return center, scale, offset, coef


def fit_pooled_var(traces, kinds, lengths, *, ridge):
    """Fit the existing mixed-history VAR across separate trajectories."""
    inputs, outputs = [], []
    for trace in traces:
        encoded = [chart(k, row) for k, row in zip(kinds, trace.T, strict=True)]
        origins = np.arange(max(lengths)-1, len(trace)-1)
        inputs.append(np.column_stack([z[origins[:, None]-np.arange(h-1,-1,-1)]
                                       for z, h in zip(encoded, lengths, strict=True)]))
        outputs.append(np.column_stack([z[origins+1] for z in encoded]))
    x, y = np.concatenate(inputs), np.concatenate(outputs)
    center, scale, offset, coef = _fit_regression(x, y, ridge)
    residual = y-offset-(x-center)/scale@coef
    factor = np.linalg.cholesky(residual.T@residual/len(x)+1e-10*np.eye(y.shape[1]))
    return MixedHistoryVAR(tuple(kinds), tuple(lengths), center, scale, offset, coef, factor)


def fit_direct(x, y, cal_x, cal_y, *, ridge):
    """Direct probabilistic log-distance readout with a held calibration covariance diagonal."""
    center, scale, offset, coef = _fit_regression(x, y, ridge)
    residual = cal_y-offset-(cal_x-center)/scale@coef
    sigma = np.sqrt(np.maximum(np.square(residual).mean(0), 1e-10))
    return dict(center=center.tolist(), scale=scale.tolist(), offset=offset.tolist(), coef=coef.tolist(),
                sigma=sigma.tolist())


def direct_paths(model, features, last, noise):
    """Sample marginal prediction errors in nm after a log-space representation probe."""
    center, scale, offset, coef, width = (np.asarray(model[name]) for name in
                                          ("center", "scale", "offset", "coef", "sigma"))
    mean = offset + (features-center)/scale@coef
    return last[:, None, None]*np.exp(np.clip(mean[:, None]+noise*width, -10., 10.))
