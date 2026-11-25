"""Coupled bistable and hidden-drive Langevin systems with finite-history rollouts."""
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import subprocess
import time
import tomllib

import numpy as np
from scipy.linalg import solve

from prism.metrics import path_metrics
from scripts.audit_data import dump


def drift(x, hidden_drive):
    nearest = np.roll(x, 1, axis=-1) + np.roll(x, -1, axis=-1) - 2 * x
    bistable = x - x**3 + .27 * nearest
    if not hidden_drive:
        return bistable
    result = np.empty_like(x)
    result[..., ::2] = bistable[..., ::2] + .8 * x[..., 1::2]
    result[..., 1::2] = -4 * x[..., 1::2]
    return result


def noise_scale(hidden_drive):
    return np.tile([.65, 2.] if hidden_drive else [.65, .65], 4)


def integrate(hidden_drive, count, frames, config, seed):
    rng = np.random.default_rng(seed)
    x = rng.choice([-1., 1.], (count, config["dimension"]))
    dt = config["integrator_dt"]
    stride = round(config["sample_dt"] / dt)
    increments = noise_scale(hidden_drive) * np.sqrt(dt)
    result = np.empty((count, frames, config["dimension"]))
    for i in range(config["burn_steps"] + frames * stride):
        x += dt * drift(x, hidden_drive) + increments * rng.normal(size=x.shape)
        after = i - config["burn_steps"]
        if after >= 0 and after % stride == 0:
            result[:, after // stride] = x
    if not np.isfinite(result).all():
        raise FloatingPointError("reference integration failed")
    return result


def test_step_size(hidden_drive, count, seed):
    rng = np.random.default_rng(seed)
    fine = rng.choice([-1., 1.], (count, 8))
    coarse = fine.copy()
    dt = .01
    increment_scale = noise_scale(hidden_drive) * np.sqrt(dt / 2)
    for _ in range(100):
        a = rng.normal(size=fine.shape) * increment_scale
        b = rng.normal(size=fine.shape) * increment_scale
        coarse += dt * drift(coarse, hidden_drive) + a + b
        fine += dt / 2 * drift(fine, hidden_drive) + a
        fine += dt / 2 * drift(fine, hidden_drive) + b
    return float(np.sqrt(np.mean((fine - coarse)**2)))


def designs(queue):
    recent = queue[..., -1, :]
    past = (queue[..., :-1, :] - recent[..., None, :]).reshape(*recent.shape[:-1], -1)
    return np.concatenate([np.ones_like(recent[..., :1]), recent, np.tanh(recent), past], axis=-1)


def fit_regressor(x, target, ridge):
    gram = x.T @ x / len(x)
    regularizer = ridge * np.eye(len(gram))
    regularizer[0, 0] = 0
    return solve(gram + regularizer, x.T @ target / len(x), assume_a="pos")


@dataclass
class Dynamics:
    matrix: np.ndarray
    noise_factor: np.ndarray

    def step(self, history, noise):
        return history[..., -1, :] + designs(history) @ self.matrix + noise @ self.noise_factor.T


def fit(paths, train_tasks, history, ridge):
    n = paths.shape[1] - history
    queue = np.stack([paths[:, i:i + n] for i in range(history)], axis=2)
    x = designs(queue).reshape(queue.shape[0] * n, -1)
    y = (paths[:, history:] - paths[:, history - 1:-1]).reshape(len(x), -1)
    matrix = fit_regressor(x, y, ridge)
    residual = y - x @ matrix
    cov = residual.T @ residual / len(residual)
    factor = np.linalg.cholesky(cov + 1e-9 * np.eye(len(cov)))
    z = np.column_stack((np.ones(paths.shape[0] * paths.shape[1]), paths.reshape(-1, paths.shape[-1])))
    readout = fit_regressor(z, train_tasks.reshape(len(z), -1), ridge)
    return Dynamics(matrix, factor), readout


def generate(dynamics, initial, steps, draws, seed):
    rng = np.random.default_rng(seed)
    history = np.repeat(initial[:, None], draws, axis=1)
    shape = (*history.shape[:2], steps, history.shape[-1])
    result = np.empty(shape)
    noise = rng.normal(size=shape)
    for i in range(steps):
        frame = dynamics.step(history, noise[:, :, i])
        history[:, :, :-1] = history[:, :, 1:]
        history[:, :, -1] = frame
        result[:, :, i] = frame
    return result


def candidate_maps(k, dim):
    # Every other coordinate is a physical observable. Candidate budget is matched.
    base = np.round(np.linspace(0, dim - 1, k)).astype(int)
    groups = {tuple(map(int, sorted((base + offset) % dim))) for offset in range(dim)}
    return sorted(groups)


def survival(paths, initial_sign):
    """Fraction not yet crossing zero, including right-censored paths."""
    at_risk = np.sign(initial_sign).reshape(-1, *([1] * (paths.ndim - 1)))
    return np.mean(np.logical_and.accumulate(paths * at_risk > 0, axis=-1),
                   axis=tuple(range(paths.ndim - 1)))


def evaluate(model, readout, windows, subset, h, cfg, seed):
    endpoint = max(cfg["histories"])
    start_idx = endpoint - h
    target_indices = np.array([0, 2, 4, 6])
    initial = windows[:, start_idx:endpoint, subset]
    shape = initial.shape
    if shape[1:] != (h, len(subset)):
        raise ValueError("bad initial history shape")
    start = time.perf_counter()
    predicted = generate(model, initial, cfg["rollout_frames"], cfg["rollout_draws"], seed)
    values = predicted @ readout[1:] + readout[0]
    seconds = time.perf_counter() - start
    reference = windows[:, endpoint:, target_indices]
    return reference, values, seconds


def main():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    cfg = tomllib.loads(Path("configs/m1_nonlinear.toml").read_text())
    horizon = max(cfg["histories"]) + cfg["rollout_frames"]
    records = []
    diagnostics = []
    start = time.perf_counter()
    for hidden_drive in (False, True):
        mechanism = "hidden_stochastic_drive" if hidden_drive else "coupled_bistable"
        for trial in range(cfg["trials"]):
            seed = cfg["seed"] + trial * 100
            print(mechanism, trial, flush=True)
            train = integrate(hidden_drive, cfg["train_replicas"], cfg["train_frames"], cfg, seed)
            validation = integrate(hidden_drive, cfg["validation_replicas"], horizon, cfg, seed + 1)
            test = integrate(hidden_drive, cfg["test_replicas"], horizon, cfg, seed + 2)
            target = train[:, :, ::2]
            scales = target.reshape(-1, target.shape[-1]).std(axis=0)
            diagnostics.append(dict(mechanism=mechanism, trial=trial, integration_rmse=test_step_size(hidden_drive, 2048, seed + 3),
                                    seed=seed, task_training_std=scales.tolist()))
            for k, h in product(cfg["budgets"], cfg["histories"]):
                for subset in candidate_maps(k, cfg["dimension"]):
                    model, readout = fit(train[..., subset], target, h, cfg["ridge"])
                    for split, paths, noise_seed in (("validation", validation, seed + 4), ("test", test, seed + 5)):
                        reference, values, seconds = evaluate(model, readout, paths, subset, h, cfg, noise_seed)
                        for j, scale in enumerate(scales):
                            metrics = path_metrics(reference[..., j], values[..., j], scale, cfg["acf_lags"])
                            survival_error = None if metrics["failed_paths"] else float(
                                np.mean(abs(survival(reference[..., j], paths[:, max(cfg["histories"]) - 1, 2 * j])
                                            - survival(values[..., j], paths[:, max(cfg["histories"]) - 1, 2 * j]))))
                            records.append(dict(mechanism=mechanism, trial=trial, split=split, K=k, H=h, mapping=subset,
                                                task=j, seed=noise_seed, history_scalar_count=k * h,
                                                cpu_seconds=seconds, sign_survival_error=survival_error, **metrics))
    summary = {
        "git_commit": commit,
        "config": cfg, "elapsed_seconds": time.perf_counter() - start,
        "diagnostics": diagnostics, "rows": records,
    }
    dump(Path("results/M1_nonlinear.json"), summary)


if __name__ == "__main__":
    main()
