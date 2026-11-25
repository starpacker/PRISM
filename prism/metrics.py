import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import wasserstein_distance


def acf(paths, lags):
    paths = np.asarray(paths)
    centered = paths - paths.mean(axis=-1, keepdims=True)
    variance = np.mean(centered**2)
    if variance <= 1e-15:
        return None
    return np.array([np.mean(centered[..., lag:] * centered[..., :-lag]) / variance for lag in lags])


def path_metrics(reference, generated, train_scale, lags):
    """Compare equal-length conditional windows and matched ensemble path statistics."""
    reference, generated = np.asarray(reference), np.asarray(generated)
    if generated.ndim != 3 or reference.shape != (generated.shape[0], generated.shape[-1]):
        raise ValueError("expected matched starts × paths × steps")
    if train_scale <= 1e-12:
        train_scale = None
    failed = ~np.isfinite(generated).all(axis=-1)
    result = {"failed_paths": int(failed.sum()), "total_paths": int(failed.size),
              "w1_normalized": None, "acf_rmse": None, "path_energy_normalized": None}
    if failed.any():
        return result
    if train_scale:
        result["w1_normalized"] = float(wasserstein_distance(reference.ravel(), generated.ravel()) / train_scale)
        steps = reference.shape[-1]
        scores = []
        for ref, paths in zip(reference, generated, strict=True):
            pair_term = pdist(paths).sum() / len(paths)**2
            scores.append((np.linalg.norm(paths - ref, axis=-1).mean() - pair_term) / np.sqrt(steps))
        result["path_energy_normalized"] = float(np.mean(scores) / train_scale)
    a, b = acf(reference, lags), acf(generated, lags)
    if a is not None and b is not None:
        result["acf_rmse"] = float(np.sqrt(np.mean((a - b)**2)))
    return result
