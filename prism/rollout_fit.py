"""Refit a shared mean transition against genuine autoregressive training windows."""
import numpy as np
from scipy.optimize import least_squares

from prism.shared import vector_features


def deterministic_rollout(weights, graph, dt, history, steps):
    queue = history.copy()
    paths = []
    for _ in range(steps):
        feature = vector_features(queue, graph, dt)
        change = np.einsum("bkfd,f->bkd", feature, weights)
        frame = queue[:, -1] + change - np.average(change, axis=1, weights=graph.masses)[:, None]
        paths.append(frame)
        queue[:, :-1] = queue[:, 1:]
        queue[:, -1] = frame
    return np.stack(paths, axis=1)


def refit_mean(weights, systems, training, dt, *, steps, examples, max_nfev, seed):
    rng = np.random.default_rng(seed)
    batches = []
    for system in systems:
        residue_xyz = training[system.key][0][1]
        by_size = {}
        for c, graph in zip(system.candidates, system.graphs, strict=True):
            by_size.setdefault((c.mapping.K, c.history), []).append((c, graph))
        for options in by_size.values():
            c, graph = options[int(rng.integers(len(options)))]
            z = c.mapping.apply(residue_xyz)
            end = rng.choice(np.arange(c.history-1,len(z)-steps), size=examples, replace=False)
            start = z[end[:, None]-np.arange(c.history-1,-1,-1)[None]]
            expected = z[end[:, None]+np.arange(1,steps+1)[None]]
            scale = max(float(np.sqrt(np.mean((expected - start[:, [-1]])**2))), 1e-4)
            batches.append((graph, start, expected, scale))

    def residual(w):
        errors = [(deterministic_rollout(w, graph, dt, start, steps) - expected).ravel() / (scale*np.sqrt(expected.size))
                  for graph, start, expected, scale in batches]
        return np.concatenate([*errors, .05*(w-weights)])

    start = residual(weights)
    optimized = least_squares(residual, weights, max_nfev=max_nfev)
    report = dict(batch_count=len(batches), steps=steps, samples_per_batch=examples, seed=seed,
                  nfev=optimized.nfev, converged=bool(optimized.success),
                  before=float(np.mean(start**2)), after=float(np.mean(optimized.fun**2)))
    return optimized.x, report
