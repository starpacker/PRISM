"""Fixed-mapping shared dynamics, task readout, free rollout and closure probe.

Design v2.0 §5 / §10 P2.  Three components, kept deliberately separate so the
information contract can be checked independently:

* ``TokenDynamics`` — a linear-Gaussian autoregression over ``H`` lags of the
  projected variables.  Variables are *heterogeneous tokens*: each has its own
  scale and support (a distance in nm, an angle in rad, a ratio).  The model
  standardises each token with training statistics, so a single linear layer
  does not have to bridge nm and rad, and it never mixes unitless ratio with
  nanometres in one dot product.

* ``Readout`` — maps ``H`` lags of variables to a task target.  It sees only
  generated/projected coordinates and static information, never future truth.

* ``generate`` — free autoregressive rollout.  It receives exactly ``H``
  permitted observed frames and then feeds its own outputs back; the generation
  loop never reads a real frame after the start.

``closure_probe`` fits an *independent* model that may additionally see a
full-observable history, and reports the held-out NLL gap against the
variable-only model.  A near-zero gap is evidence of closure; a positive gap
means the variables are missing information, and the sign is reported either
way (design §5: "校准后报告正负差").

None of this reads a trajectory beyond the frames it is given.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve


# --------------------------------------------------------------------------
# Windowing
# --------------------------------------------------------------------------


def make_windows(values: np.ndarray, H: int, L: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Cut (T, d) series into (history, future) windows.

    Only complete windows are kept.  Windows from the same trajectory are kept
    together by the caller (see ``split_windows``).
    """
    values = np.asarray(values, dtype=np.float64)
    T = len(values)
    if T < H + L:
        raise ValueError(f"series too short: {T} < H + L = {H + L}")
    starts = np.arange(T - H - L + 1)
    hist = np.stack([values[s:s + H] for s in starts])
    future = np.stack([values[s + H:s + H + L] for s in starts])
    return hist, future


def split_windows(n_traj: int, holdout_frac: float = 0.25, seed: int = 0):
    """Trajectory-level train/val/test split.  Never splits inside a trajectory."""
    if not 0 < holdout_frac < 0.5:
        raise ValueError("holdout_frac must be in (0, 0.5)")
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_traj)
    n_val = max(1, int(round(n_traj * holdout_frac)))
    n_test = n_val
    return (sorted(order[:n_traj - 2 * n_val].tolist()),
            sorted(order[n_traj - 2 * n_val:n_traj - n_val].tolist()),
            sorted(order[n_traj - n_val:].tolist()))


# --------------------------------------------------------------------------
# Token-aware linear-Gaussian dynamics
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TokenDynamics:
    """``z_{t+1} ~ N(A [z_{t-H+1..t}], Sigma)`` in standardised token space."""

    history: int
    mean: np.ndarray            # (d,) training mean per token
    scale: np.ndarray           # (d,) training std per token
    coef: np.ndarray            # (H*d + 1, d)  last row = intercept
    noise: np.ndarray           # (d, d) Cholesky factor of the residual cov
    ridge: float = 1e-4

    # -- construction -----------------------------------------------------
    @classmethod
    def fit(cls, histories: np.ndarray, futures: np.ndarray, ridge: float = 1e-4):
        histories = np.asarray(histories, dtype=np.float64)
        futures = np.asarray(futures, dtype=np.float64)
        if histories.ndim != 3:
            raise ValueError("histories must be (n, H, d)")
        n, H, d = histories.shape
        if futures.ndim != 3 or futures.shape[0] != n or futures.shape[2] != d:
            raise ValueError("futures must be (n, L, d) aligned with histories")
        flat = histories.reshape(n * H, d)
        mean = flat.mean(axis=0)
        scale = flat.std(axis=0)
        scale[scale < 1e-9] = 1.0          # a constant token is not information
        z = (histories - mean) / scale
        y = (futures[:, 0, :] - mean) / scale
        x = _lag_inputs(z)
        gram = x.T @ x / len(x)
        coef = solve(gram + ridge * np.eye(len(gram)), x.T @ y / len(x), assume_a="pos")
        resid = y - x @ coef
        cov = resid.T @ resid / len(resid)
        return cls(H, mean, scale, coef, _chol(cov), ridge)

    # -- use --------------------------------------------------------------
    def step(self, history: np.ndarray, rng) -> np.ndarray:
        """One stochastic step from ``history`` of shape (H, d) or (n, H, d)."""
        history = np.asarray(history, dtype=np.float64)
        single = history.ndim == 2
        h = history[None] if single else history
        if h.ndim != 3 or h.shape[1:] != (self.history, self.mean.size):
            raise ValueError("history shape does not match the model")
        out = self.step_with_innovation(h, rng.normal(size=(len(h), self.mean.size)))
        return out[0] if single else out

    def step_with_innovation(self, histories: np.ndarray, innovation: np.ndarray) -> np.ndarray:
        """Advance a batch with supplied standard-normal increments."""
        if (histories.ndim != 3 or histories.shape[1:] != (self.history, self.mean.size)
                or innovation.shape != (len(histories), self.mean.size)):
            raise ValueError("history or innovation shape does not match the model")
        z = (histories - self.mean) / self.scale
        mean = _lag_inputs(z) @ self.coef
        return (mean + innovation @ self.noise.T) * self.scale + self.mean


def _lag_inputs(z: np.ndarray) -> np.ndarray:
    """(n, H, d) -> (n, H*d + 1) with a trailing intercept, oldest lag first."""
    n, H, d = z.shape
    if H == 1:
        return np.concatenate([z[:, 0], np.ones((n, 1))], axis=1)
    # oldest -> newest so the coefficient layout matches (H*d, d)
    return np.concatenate([z.reshape(n, H * d), np.ones((n, 1))], axis=1)


def _chol(cov: np.ndarray) -> np.ndarray:
    cov = 0.5 * (cov + cov.T)
    vals, vecs = np.linalg.eigh(cov)
    return vecs * np.sqrt(np.maximum(vals, 1e-12))


def generate(model: TokenDynamics, observed: np.ndarray, steps: int,
             samples: int, seed: int) -> np.ndarray:
    """Free rollout: exactly H permitted frames in, generated frames only after.

    Returns (samples, steps, d).  The loop never touches a real future frame.
    """
    observed = np.asarray(observed, dtype=np.float64)
    if observed.shape != (model.history, model.mean.size):
        raise ValueError("rollout requires exactly the declared observed history")
    if steps < 1 or samples < 1 or not np.isfinite(observed).all():
        raise ValueError("invalid rollout request")
    rng = np.random.default_rng(seed)
    queue = np.broadcast_to(observed, (samples, *observed.shape)).copy()
    out = np.empty((samples, steps, model.mean.size))
    for i in range(steps):
        nxt = model.step(queue, rng)
        out[:, i] = nxt
        if model.history > 1:
            queue[:, :-1] = queue[:, 1:]
        queue[:, -1] = nxt
    return out


def _batch_inputs(observed, innovations, history, dimension):
    observed, innovations = (np.asarray(x, dtype=float) for x in (observed, innovations))
    if (observed.ndim != 3 or observed.shape[1:] != (history, dimension)
            or not np.isfinite(observed).all()):
        raise ValueError("rollout requires exactly the declared initial history")
    if (innovations.ndim != 4 or innovations.shape[0] != len(observed)
            or innovations.shape[3] != dimension
            or min(innovations.shape) < 1 or not np.isfinite(innovations).all()):
        raise ValueError("expected finite batch/sample/step innovations")
    return observed, innovations


def generate_batch(model: TokenDynamics, observed, innovations):
    """Roll out finite lag models with explicit (batch, samples, steps, d) noise."""
    observed, innovations = _batch_inputs(observed, innovations, model.history, model.mean.size)
    batch, samples, steps, d = innovations.shape
    queue = np.broadcast_to(observed[:, None], (batch, samples, model.history, d)).copy()
    queue = queue.reshape(batch * samples, model.history, d)
    paths = np.empty_like(innovations)
    for t in range(steps):
        following = model.step_with_innovation(queue, innovations[:, :, t].reshape(-1, d))
        queue[:, :-1] = queue[:, 1:]
        queue[:, -1] = following
        paths[:, :, t] = following.reshape(batch, samples, d)
    return paths


# --------------------------------------------------------------------------
# Task readout
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Readout:
    """Linear-Gaussian readout on H lags of variables (training-space only)."""

    history: int
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray            # (H*d + 1, 1)
    noise_std: float

    @classmethod
    def fit(cls, histories: np.ndarray, targets: np.ndarray, ridge: float = 1e-4):
        histories = np.asarray(histories, dtype=np.float64)
        targets = np.asarray(targets, dtype=np.float64).reshape(len(histories), -1)
        if targets.shape[1] != 1:
            raise ValueError("v1 readout predicts one scalar target")
        flat = histories.reshape(-1, histories.shape[-1])
        mean, scale = flat.mean(axis=0), flat.std(axis=0)
        scale[scale < 1e-9] = 1.0
        z = (histories - mean) / scale
        x = _lag_inputs(z)
        gram = x.T @ x / len(x)
        coef = solve(gram + ridge * np.eye(len(gram)),
                     x.T @ targets.reshape(-1) / len(x), assume_a="pos")
        resid = targets.reshape(-1) - x @ coef
        return cls(histories.shape[1], mean, scale, coef, max(resid.std(), 1e-9))

    def predict(self, histories: np.ndarray) -> tuple[np.ndarray, float]:
        histories = np.asarray(histories, dtype=np.float64)
        if histories.ndim == 2:
            histories = histories[None]
        if histories.ndim != 3 or histories.shape[1:] != (self.history, self.mean.size):
            raise ValueError("history shape does not match the readout")
        z = (histories - self.mean) / self.scale
        return _lag_inputs(z) @ self.coef, self.noise_std


# --------------------------------------------------------------------------
# Independent closure probe
# --------------------------------------------------------------------------


def closure_probe(histories: np.ndarray, extra: np.ndarray, futures: np.ndarray,
                  *, evaluation: tuple[np.ndarray, np.ndarray, np.ndarray],
                  ridge: float = 1e-4) -> dict:
    """Does a full-observable history predict ``z_next`` better than ``Z`` alone?

    ``histories`` (n, H, d) is the variable history; ``extra`` (n, H, m) is a
    concurrent full-observable history the variable-only model never sees.  Both
    models use the same linear-Gaussian estimator and are scored on the same
    held-out windows in `evaluation` by Gaussian NLL. The augmented model has
    more predictors. The probe is independent of
    ``TokenDynamics`` (separate fit), so a small gap is not an artefact of
    sharing weights.
    """
    histories = np.asarray(histories, dtype=np.float64)
    extra = np.asarray(extra, dtype=np.float64)
    futures = np.asarray(futures, dtype=np.float64)
    n, H, d = histories.shape
    if futures.ndim != 3 or futures.shape[0] != n or futures.shape[2] != d:
        raise ValueError("probe predicts the same d variables, one step ahead")
    if extra.ndim != 3 or extra.shape[:2] != (n, H):
        raise ValueError("extra must be (n, H, m) concurrent with the history")
    test_hist, test_extra, test_future = map(np.asarray, evaluation)
    if (test_hist.ndim != 3 or test_hist.shape[1:] != (H, d)
            or test_extra.shape != (len(test_hist), H, extra.shape[2])
            or test_future.shape != (len(test_hist), 1, d)
            or futures.shape[1] != 1 or not n or not len(test_hist)):
        raise ValueError("closure probe requires aligned, nonempty one-step windows")
    y = futures[:, 0, :]

    def fit_nll(train, test):
        mu, sd = train.mean(0), train.std(0)
        sd[sd < 1e-9] = 1.0
        a = _lag_inputs((train - mu) / sd)
        gram = a.T @ a / n
        coef = solve(gram + ridge * np.eye(len(gram)), a.T @ y / n, assume_a="pos")
        resid = y - a @ coef
        cov = resid.T @ resid / n
        expected = _lag_inputs((test - mu) / sd) @ coef
        return _gaussian_nll(test_future[:, 0, :] - expected, cov)

    base = fit_nll(histories, test_hist)
    aug = fit_nll(np.concatenate([histories, extra], axis=2),
                  np.concatenate([test_hist, test_extra], axis=2))
    return {"nll_variables": base, "nll_variables_plus_full": aug,
            "gap": float(base - aug),          # >0 means extra info helped
            "closed_within": float(abs(base - aug))}


def _gaussian_nll(resid: np.ndarray, cov: np.ndarray) -> float:
    d = cov.shape[0]
    sign, logdet = np.linalg.slogdet(cov + 1e-9 * np.eye(d))
    inv = np.linalg.pinv(cov + 1e-9 * np.eye(d))
    quad = np.einsum("ni,ij,nj->n", resid, inv, resid)
    return float(0.5 * (quad + logdet + d * np.log(2 * np.pi)).mean())
