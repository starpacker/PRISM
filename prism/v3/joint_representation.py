"""CDF probes that keep both onset margins fixed while testing dependence."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax


def dependence_basis(margins):
    """Convex mixtures of independent and two extremal rank couplings."""
    margins = np.asarray(margins, dtype=float)
    if (margins.ndim != 3 or margins.shape[1] != 2 or not np.isfinite(margins).all()
            or np.any((margins < 0) | (margins > 1)) or np.any(np.diff(margins, axis=-1) < 0)):
        raise ValueError("expected two valid onset CDFs on the same lead grid")
    a, b = margins[:, 0], margins[:, 1]
    base = a * b
    extremes = np.stack((np.minimum(a, b), np.maximum(a + b - 1., 0.)), axis=-1)
    return base, extremes - base[..., None]


def _coupling_weights(x, coefficient):
    return softmax(np.column_stack((np.zeros(len(x)), x @ coefficient)), axis=1)[:, 1:]


def fit_dependence(features, margins, outcome, *, penalty):
    """Fit window-level coupling weights with fold-out margin predictions."""
    features = np.asarray(features, dtype=float)
    base, basis = dependence_basis(margins)
    outcome = np.asarray(outcome, dtype=float)
    if (features.ndim != 2 or len(features) != len(base) or outcome.shape != base.shape or not base.size
            or not np.isfinite(features).all() or not np.isin(outcome, [0., 1.]).all()
            or not np.isfinite(penalty) or penalty <= 0):
        raise ValueError("invalid coupling training inputs")
    center = features.mean(0)
    scale = features.std(0)
    scale[scale < 1e-12] = 1.
    x = np.column_stack((np.ones(len(features)), (features - center) / scale))

    def brier_and_gradient(packed):
        coefficient = packed.reshape(x.shape[1], 2)
        weights = _coupling_weights(x, coefficient)
        error = base + np.einsum("nli,ni->nl", basis, weights) - outcome
        brier = np.mean(error ** 2)
        derivative = 2. * np.einsum("nl,nli->ni", error, basis) / error.size
        gradient = x.T @ (weights * (derivative - (derivative * weights).sum(1, keepdims=True)))
        gradient[1:] += 2. * penalty * coefficient[1:]
        return brier + penalty * np.sum(coefficient[1:] ** 2), gradient.ravel()

    initial = np.zeros((x.shape[1], 2))
    initial[0] = -1.5
    constraint = [(-8., 8.)] * initial.size
    fit = minimize(brier_and_gradient, initial.ravel(), method="L-BFGS-B", jac=True, bounds=constraint,
                   options={"ftol": 1e-11, "gtol": 1e-7, "maxiter": 300})
    if not fit.success:
        raise RuntimeError(f"coupling fit failed: {fit.message}")
    return dict(center=center, scale=scale, coefficient=fit.x.reshape(initial.shape))


def predict_dependence(model, features, margins):
    base, basis = dependence_basis(margins)
    features = np.asarray(features, dtype=float)
    if features.shape != (len(base), len(model["center"])) or not np.isfinite(features).all():
        raise ValueError("coupling features differ from fitted inputs")
    x = np.column_stack((np.ones(len(features)), (features - model["center"]) / model["scale"]))
    weights = _coupling_weights(x, model["coefficient"])
    return base + np.einsum("nli,ni->nl", basis, weights)
