"""Fixed finite-history stochastic baseline and autonomous rollout interface."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve


def shuffled_past(windows, rng):
    """Permute past frames independently in each window and retain its anchor."""
    indices = np.argsort(rng.random(windows.shape[:2])[:, :-1], axis=1)
    order = np.column_stack((indices, np.full(len(windows), windows.shape[1] - 1)))
    return windows[np.arange(len(windows))[:, None], order]


def _history_input(windows, pool_past):
    if pool_past:
        windows = np.concatenate((windows[:, :-1].mean(axis=1, keepdims=True), windows[:, -1:]), axis=1)
    return windows.transpose(0, 3, 1, 2).reshape(len(windows) * 3, -1)


@dataclass(frozen=True)
class LinearDynamics:
    mean: np.ndarray
    coefficients: np.ndarray
    noise_factor: np.ndarray
    history: int
    masses: np.ndarray
    pool_past: bool = False

    @classmethod
    def fit(cls, trajectories, history, ridge=1e-4, masses=None, *, shuffle_seed=None, pool_past=False):
        if pool_past and history < 2:
            raise ValueError("past pooling requires at least two frames")
        trajectories = tuple(np.asarray(x, dtype=np.float64) for x in trajectories)
        mean = np.concatenate(trajectories).mean(axis=0)
        beads = len(mean)
        masses = np.ones(beads) if masses is None else np.asarray(masses)
        inputs, targets = [], []
        shuffler = None if shuffle_seed is None else np.random.default_rng(shuffle_seed)
        for xyz in trajectories:
            if len(xyz) <= history:
                raise ValueError("training segment is too short for requested history")
            xyz = xyz - mean
            n = len(xyz) - history
            x = np.stack([xyz[i:i + n] for i in range(history)], axis=1)
            if shuffler is not None:
                x = shuffled_past(x, shuffler)
            inputs.append(_history_input(x, pool_past))
            targets.append(xyz[history:].transpose(0, 2, 1).reshape(n * 3, beads))
        x, y = np.concatenate(inputs), np.concatenate(targets)
        gram = x.T @ x / len(x)
        coeff = solve(gram + ridge * np.eye(len(gram)), x.T @ y / len(x), assume_a="pos")
        residual = y - x @ coeff
        cov = residual.T @ residual / len(residual)
        values, vectors = np.linalg.eigh(cov)
        factor = vectors * np.sqrt(np.maximum(values, 1e-12))
        return cls(mean, coeff, factor, history, masses, pool_past)

    def step(self, queue, rng):
        shape = queue.shape
        centered = _history_input(queue - self.mean, self.pool_past).reshape(shape[0], 3, -1)
        mean = (centered @ self.coefficients).transpose(0, 2, 1) + self.mean
        noise = (rng.normal(size=(shape[0], 3, shape[2])) @ self.noise_factor.T).transpose(0, 2, 1)
        frames = mean + noise
        return frames - np.average(frames - self.mean, axis=-2, weights=self.masses)[:, None, :]


def _advance(model, queue, steps, rng, shuffler=None):
    result = np.empty((len(queue), steps, *model.mean.shape))
    for index in range(steps):
        window = queue if shuffler is None else shuffled_past(queue, shuffler)
        result[:, index] = model.step(window, rng)
        queue[:, :-1] = queue[:, 1:]
        queue[:, -1] = result[:, index]
    return result


def generate(model, observed_history, steps, samples, seed, *, shuffle_seed=None):
    """Receive exactly H allowed frames, then update the queue from generated frames."""
    observed_history = np.asarray(observed_history)
    if observed_history.shape != (model.history, *model.mean.shape):
        raise ValueError("rollout requires exactly the declared observed history")
    if steps < 1 or samples < 1 or not np.isfinite(observed_history).all():
        raise ValueError("invalid rollout request")
    rng = np.random.default_rng(seed)
    queue = np.broadcast_to(observed_history, (samples, *observed_history.shape)).copy()
    shuffler = None if shuffle_seed is None else np.random.default_rng(shuffle_seed)
    return _advance(model, queue, steps, rng, shuffler)


def generate_cold(model, anchor, steps, samples, seed):
    """Generate a warm-up history and reanchor its endpoint to the observed frame."""
    anchor = np.asarray(anchor)
    if anchor.shape != model.mean.shape or steps < 1 or samples < 1 or not np.isfinite(anchor).all():
        raise ValueError("cold start requires one finite frame of the selected coordinates")
    if model.history == 1:
        return generate(model, anchor[None], steps, samples, seed)
    rng_seed = np.random.SeedSequence(seed)
    warm_seed, future_seed = [int(s.generate_state(1)[0]) for s in rng_seed.spawn(2)]
    repeated = np.broadcast_to(anchor, (model.history, *anchor.shape))
    warmup = generate(model, repeated, model.history - 1, samples, warm_seed)
    queue = np.concatenate((np.broadcast_to(anchor, (samples, 1, *anchor.shape)), warmup), axis=1)
    queue += anchor - queue[:, -1:]
    return _advance(model, queue, steps, np.random.default_rng(future_seed))
