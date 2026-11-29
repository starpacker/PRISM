"""Cross-fitted additive hazard correction for measured peer coordinates."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def fit_offset(design, baseline, events, weights, *, penalty):
    """Learn a low-capacity dynamic correction with a frozen static offset."""
    x, p, y, weight = map(np.asarray, (design, baseline, events, weights))
    total = weight.sum()
    scale = np.maximum(np.sqrt((weight @ (x*x))/total), .05)
    normalized = np.clip(x/scale, -4., 4.)
    offset = logit(np.clip(p, 1e-8, 1.-1e-8))

    def objective(coef):
        z = offset + normalized @ coef
        loss = (weight @ (np.logaddexp(0., z)-z*y))/total + .5*penalty*np.dot(coef, coef)
        gradient = normalized.T @ (weight*(expit(z)-y))/total + penalty*coef
        return loss, gradient

    fitted = minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",
                      options={"ftol":1e-12,"maxiter":150})
    if not fitted.success or not np.isfinite(fitted.x).all():
        raise ValueError(f"auxiliary hazard fit failed: {fitted.message}")
    return dict(scale=scale.tolist(),coefficients=fitted.x.tolist())


def apply_offset(design, baseline, model):
    delta = np.clip(np.asarray(design)/model["scale"], -4.,4.) @ model["coefficients"]
    baseline = np.asarray(baseline)
    adjusted = expit(logit(np.clip(baseline,1e-8,1.-1e-8))+delta)
    return np.where(delta==0.,baseline,adjusted)


def design(peers, basins, leads, horizon):
    """Make each correction term vanish when the measured deviation is zero."""
    peers, basins, leads = map(np.asarray, (peers, basins, leads))
    u = leads / horizon
    context = np.column_stack((np.ones(len(leads)), peers[:,:5], np.eye(3)[basins], u, u*u))
    return (context[:,:,None]*peers[:,None,-2:]).reshape(len(peers),-1)
