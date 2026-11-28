"""Fixed-size exponential memory for typed scalar coarse coordinates."""

from dataclasses import dataclass

import numpy as np

from prism.memory import discounted_past
from prism.v2.dynamics import TokenDynamics


@dataclass(frozen=True)
class StreamingMemory:
    """Predict from the current coordinates and an exponential past summary."""

    transition: TokenDynamics
    observed_frames: int
    decay: float

    @classmethod
    def fit(cls, histories, futures, *, half_life_ns, stride_ns, ridge=1e-4):
        histories = np.asarray(histories, dtype=float)
        if histories.ndim != 3 or histories.shape[1] < 2 or not len(histories):
            raise ValueError("training requires a batch of complete observed histories")
        if not all(np.isfinite(t) and t > 0 for t in (half_life_ns, stride_ns)):
            raise ValueError("memory times must be positive and finite")
        decay = float(2 ** (-stride_ns / half_life_ns))
        if not 0 < decay < 1:
            raise ValueError("memory times are too different for a finite-precision decay")
        summary = discounted_past(histories.swapaxes(0, 1), decay)[-1]
        compressed = np.stack((summary, histories[:, -1]), axis=1)
        return cls(TokenDynamics.fit(compressed, futures, ridge=ridge), histories.shape[1], decay)

    @property
    def cached_scalars(self):
        return 2 * self.transition.mean.size

    def generate(self, observed, steps, samples, seed):
        observed = np.asarray(observed, dtype=float)
        d = self.transition.mean.size
        if observed.shape != (self.observed_frames, d) or not np.isfinite(observed).all():
            raise ValueError("rollout requires exactly the declared initial history")
        if steps < 1 or samples < 1:
            raise ValueError("rollout requires positive steps and samples")
        summary = discounted_past(observed, self.decay)[-1]
        state = np.broadcast_to(np.stack((summary, observed[-1])), (samples, 2, d)).copy()
        paths = np.empty((samples, steps, d))
        rng = np.random.default_rng(seed)
        for t in range(steps):
            paths[:, t] = self.transition.step(state, rng)
            state[:, 0] = self.decay * state[:, 0] + (1 - self.decay) * state[:, 1]
            state[:, 1] = paths[:, t]
        return paths

    def generate_batch(self, observed, innovations):
        """Roll out independent prefixes with explicit (batch, samples, steps, d) noise."""
        observed, innovations = (np.asarray(x, dtype=float) for x in (observed, innovations))
        d = self.transition.mean.size
        if (observed.ndim != 3 or observed.shape[1:] != (self.observed_frames, d)
                or not np.isfinite(observed).all()):
            raise ValueError("rollout requires exactly the declared initial history")
        if (innovations.ndim != 4 or innovations.shape[0] != len(observed) or innovations.shape[3] != d
                or min(innovations.shape) < 1 or not np.isfinite(innovations).all()):
            raise ValueError("expected finite batch/sample/step innovations")
        batch, samples, steps, _ = innovations.shape
        summary = discounted_past(observed.swapaxes(0, 1), self.decay)[-1]
        initial = np.stack((summary, observed[:, -1]), axis=1)
        state = np.broadcast_to(initial[:, None], (batch, samples, 2, d)).copy().reshape(-1, 2, d)
        paths = np.empty((batch, samples, steps, d))
        for t in range(steps):
            following = self.transition.step_with_innovation(state, innovations[:, :, t].reshape(-1, d))
            state[:, 0] = self.decay * state[:, 0] + (1.0 - self.decay) * state[:, 1]
            state[:, 1] = following
            paths[:, :, t] = following.reshape(batch, samples, d)
        return paths
