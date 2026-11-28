"""Fixed-size exponential memory for typed scalar coarse coordinates."""

from dataclasses import dataclass

import numpy as np

from prism.memory import discounted_past
from prism.v2.dynamics import TokenDynamics, _batch_inputs


def _encode(histories, decays):
    past = histories.swapaxes(0, 1)
    summaries = [discounted_past(past, decay)[-1] for decay in decays]
    return np.stack((*summaries, histories[:, -1]), axis=1)


def _generate_batch(transition, observed, innovations, observed_frames, decays):
    observed, innovations = _batch_inputs(observed, innovations, observed_frames, transition.mean.size)
    batch, samples, steps, d = innovations.shape
    initial = _encode(observed, decays)
    state = np.broadcast_to(initial[:, None], (batch, samples, len(decays) + 1, d)).copy()
    state = state.reshape(batch * samples, len(decays) + 1, d)
    decays = np.asarray(decays)[None, :, None]
    paths = np.empty_like(innovations)
    for t in range(steps):
        following = transition.step_with_innovation(state, innovations[:, :, t].reshape(-1, d))
        state[:, :-1] = decays * state[:, :-1] + (1.0 - decays) * state[:, -1:]
        state[:, -1] = following
        paths[:, :, t] = following.reshape(batch, samples, d)
    return paths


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
        compressed = _encode(histories, (decay,))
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
        return _generate_batch(self.transition, observed, innovations, self.observed_frames, (self.decay,))


@dataclass(frozen=True)
class MultiTimescaleMemory:
    """Current coordinates and a bank of fixed exponential summaries."""

    transition: TokenDynamics
    observed_frames: int
    decays: tuple[float, ...]

    @classmethod
    def fit(cls, histories, futures, *, half_lives_ns, stride_ns, ridge=1e-4):
        histories = np.asarray(histories, dtype=float)
        if histories.ndim != 3 or histories.shape[1] < 2 or not len(histories):
            raise ValueError("training requires a batch of complete observed histories")
        half_lives = tuple(half_lives_ns)
        if (not np.isfinite(stride_ns) or stride_ns <= 0 or not half_lives
                or any(not np.isfinite(h) or h < 0 for h in half_lives)):
            raise ValueError("memory times must be finite and nonnegative, with positive stride")
        # Zero half-life retains precisely the preceding frame.
        decays = tuple(2 ** (-stride_ns / h) if h else 0.0 for h in half_lives)
        if any(d >= 1 for d in decays) or len(set(decays)) != len(decays):
            raise ValueError("memory times must yield distinct, representable decays")
        transition = TokenDynamics.fit(_encode(histories, decays), futures, ridge=ridge)
        return cls(transition, histories.shape[1], decays)

    @property
    def cached_scalars(self):
        return (1 + len(self.decays)) * self.transition.mean.size

    def generate_batch(self, observed, innovations):
        return _generate_batch(self.transition, observed, innovations, self.observed_frames, self.decays)
