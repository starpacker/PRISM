"""Streaming exponential memory with an explicit, fixed-size dynamical state."""
from dataclasses import dataclass

import numpy as np

from prism.dynamics import LinearDynamics


def discounted_past(xyz, decay):
    memory = np.empty_like(xyz)
    memory[0] = xyz[0]
    for i in range(1, len(xyz)):
        memory[i] = decay * memory[i - 1] + (1. - decay) * xyz[i - 1]
    return memory


@dataclass(frozen=True)
class ExponentialMemory:
    model: LinearDynamics
    observed_frames: int
    decay: float

    @classmethod
    def fit(cls, trajectories, observed_frames, decay, ridge, masses):
        if observed_frames < 2 or not 0. < decay < 1.:
            raise ValueError("invalid observed initialization or exponential decay")
        fit = []
        for xyz in trajectories:
            if len(xyz) <= observed_frames:
                raise ValueError("training trajectory too short for observed initialization")
            memory = discounted_past(xyz, decay)
            start = observed_frames - 1
            fit.extend(np.stack((memory[start:-1], xyz[start:-1], xyz[start+1:]), axis=1))
        return cls(LinearDynamics.fit(fit, 2, ridge, masses), observed_frames, decay)

    @property
    def cached_scalars(self):
        return 2 * self.model.mean.size

    def generate(self, initial, steps, draws, seed):
        initial = np.asarray(initial)
        if initial.shape != (self.observed_frames, *self.model.mean.shape):
            raise ValueError("expected exactly the allowed observed initialization frames")
        if min(steps, draws) < 1 or not np.isfinite(initial).all():
            raise ValueError("invalid forecast request")
        rng = np.random.default_rng(seed)
        summary = discounted_past(initial, self.decay)[-1]
        state = np.broadcast_to(np.stack((summary, initial[-1])), (draws, 2, *summary.shape)).copy()
        paths = np.empty((draws, steps, *summary.shape))
        for i in range(steps):
            paths[:, i] = self.model.step(state, rng)
            state[:, 0] = self.decay * state[:, 0] + (1. - self.decay) * state[:, 1]
            state[:, 1] = paths[:, i]
        return paths
