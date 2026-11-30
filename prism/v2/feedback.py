"""Counterfactual edge ablation for linear token rollout."""
import numpy as np

from prism.v2.dynamics import TokenDynamics


def generate_ablated(model: TokenDynamics, observed, steps, samples, seed, cut=()):
    """Remove selected (source, destination) effects only at generated lags.

    Removal sets the edge's centered input to zero, not the physical token.
    Observed lag contributions and correlated innovations stay unchanged.
    """
    observed = np.asarray(observed, dtype=float)
    d, h = len(model.mean), model.history
    if observed.shape != (h, d) or not np.isfinite(observed).all() or min(steps, samples) < 1:
        raise ValueError('invalid rollout request')
    edges = set(cut)
    if any(not (0 <= i < d and 0 <= j < d) or i == j for i,j in edges):
        raise ValueError('invalid cross-token edge')
    rng = np.random.default_rng(seed)
    queue = np.broadcast_to(observed, (samples,h,d)).copy()
    out = np.empty((samples,steps,d))
    coef = model.coef[:-1].reshape(h,d,d)
    for k in range(steps):
        nxt = model.step(queue,rng)
        n = min(k,h)
        if n and edges:
            z = (queue[:,-n:] - model.mean) / model.scale
            for i,j in sorted(edges):
                nxt[:,j] -= (z[:,:,i] @ coef[-n:,i,j]) * model.scale[j]
        out[:,k] = nxt
        queue[:,:-1] = queue[:,1:]
        queue[:,-1] = nxt
    return out
