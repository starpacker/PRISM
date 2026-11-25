"""Analytic conditional laws for stationary linear Gaussian dynamics."""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.linalg import solve_discrete_lyapunov, cho_factor, cho_solve


@dataclass(frozen=True)
class GaussianSystem:
    A: np.ndarray
    Q: np.ndarray

    def __post_init__(self):
        if (self.A.ndim != 2 or self.A.shape[0] != self.A.shape[1]
                or self.A.shape != self.Q.shape or not np.allclose(self.Q, self.Q.T)
                or np.max(abs(np.linalg.eigvals(self.A))) >= 1
                or np.min(np.linalg.eigvalsh(self.Q)) <= 0):
            raise ValueError("a stable transition and positive-definite innovation covariance are required")

    @cached_property
    def stationary(self):
        covariance = solve_discrete_lyapunov(self.A, self.Q)
        return (covariance + covariance.T) / 2

    def simulate(self, steps, count, seed):
        rng = np.random.default_rng(seed)
        initial = rng.normal(size=(count, len(self.A))) @ np.linalg.cholesky(self.stationary).T
        innovations = rng.normal(size=(steps - 1, count, len(self.A))) @ np.linalg.cholesky(self.Q).T
        frames = np.empty((steps, *initial.shape))
        frames[0] = initial
        for step, innovation in enumerate(innovations, 1):
            frames[step] = frames[step - 1] @ self.A.T + innovation
        return frames.transpose(1, 0, 2)


def state_lags(system, max_lag):
    result = [system.stationary]
    for _ in range(max_lag):
        result.append(system.A @ result[-1])
    return result


def covariance_blocks(system, left, left_times, right, right_times):
    max_lag = max(abs(t - s) for t in left_times for s in right_times)
    lags = state_lags(system, max_lag)
    return np.block([[left @ (lags[t - s] if t >= s else lags[s - t].T) @ right.T
                      for s in right_times] for t in left_times])


def conditional_future(system, mapping, history, task, horizon):
    times = range(1 - history, 1)
    future = [horizon] if np.isscalar(horizon) else horizon
    xx = covariance_blocks(system, mapping, times, mapping, times)
    yx = covariance_blocks(system, task, future, mapping, times)
    yy = covariance_blocks(system, task, future, task, future)
    coefficient = cho_solve(cho_factor(xx, lower=True), yx.T).T
    residual = yy - coefficient @ yx.T
    return coefficient, (residual + residual.T) / 2
