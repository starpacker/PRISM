"""Training-only evidence for context beyond a measured query pair."""
import numpy as np


def partial_scores(controls, features, target):
    design = np.column_stack((np.ones(len(target)), controls))
    residual_y = target - design @ np.linalg.lstsq(design, target, rcond=1e-7)[0]
    residual_x = features - design @ np.linalg.lstsq(design, features, rcond=1e-7)[0]
    norms = np.linalg.norm(residual_x, axis=0) * np.linalg.norm(residual_y)
    return np.divide(np.abs(residual_x.T @ residual_y), norms, out=np.zeros(features.shape[1]),
                     where=norms > 1e-10)


def context_boundaries(trajectories, endpoints, history, horizon):
    """Score candidate cut boundaries from train residual prediction of future Q2."""
    a, b = endpoints
    controls, features, targets = [], [], []
    for xyz in trajectories:
        ids = np.arange(history - 1, len(xyz) - horizon)
        if not len(ids):
            raise ValueError("training trajectory too short for context score")
        endpoint_distance = np.linalg.norm(xyz[:, a] - xyz[:, b], axis=-1)
        controls.append(endpoint_distance[ids[:, None] - np.arange(history - 1, -1, -1)])
        current = xyz[ids]
        features.append(np.concatenate([np.linalg.norm(current - current[:, i:i + 1], axis=-1)
                                        for i in endpoints], axis=1))
        targets.append(endpoint_distance[ids + horizon])
    scores = partial_scores(np.concatenate(controls), np.concatenate(features), np.concatenate(targets))
    importance = scores.reshape(2, -1).max(axis=0)
    importance[[a, b]] = 0.
    return np.r_[0., np.maximum(importance[:-1], importance[1:])]
