"""Exhaustive Gaussian coordinate-subset risk and cross-task comparisons."""
from collections import defaultdict
import csv
from itertools import combinations
from pathlib import Path
import subprocess
import time
import tomllib

import numpy as np
from scipy.linalg import block_diag, cho_factor, cho_solve, eigh, expm

from prism.gaussian import GaussianSystem, conditional_future, covariance_blocks
from scripts.audit_data import dump


def mechanisms():
    dim = 8
    identity = np.eye(dim)
    tasks = identity[[0, 2, 4, 6]]
    # A weakly observed, persistent variable drives its local measured coordinate.
    observable_pair = np.array([[.20, .55], [0, .97]])
    observable = GaussianSystem(block_diag(*[observable_pair] * 4),
                                np.diag(np.tile([.18, .018], 4)))
    # Current innovation in the hidden driver is independent of past sensor readings.
    noisy_pair = np.array([[.25, .8], [0, 0]])
    noisy = GaussianSystem(block_diag(*[noisy_pair] * 4),
                           np.diag(np.tile([.12, .80], 4)))
    # Positive control for a universal representation. Tasks share the slow signal.
    shared = GaussianSystem(np.diag([.97, .65, .4, .25, .2, .2, .2, .2]),
                            np.diag([.06, .02, .02, .02, .02, .02, .02, .02]))
    shared_tasks = np.repeat(identity[[0]], 4, axis=0) + .25 * identity[1:5]
    # Four underdamped coordinates with a free-end nearest-neighbor spring network.
    differences = np.diff(np.eye(4), axis=0)
    stiffness = np.diag([.7, 1., 1.4, 1.8]) + .45 * differences.T @ differences
    continuous = np.block([[np.zeros((4, 4)), np.eye(4)], [-stiffness, -.35 * np.eye(4)]])
    stationary = block_diag(np.linalg.inv(stiffness), np.eye(4))
    transition = expm(.2 * continuous)
    oscillator = GaussianSystem(transition, stationary - transition @ stationary @ transition.T)
    return {"observable_hidden": (observable, tasks), "independent_driver": (noisy, tasks),
            "shared_slow": (shared, shared_tasks), "coupled_oscillators": (oscillator, identity[:4])}


def learning_projections(paths, lag):
    mean = paths.reshape(-1, paths.shape[-1]).mean(axis=0)
    points = paths - mean
    flat = points.reshape(-1, points.shape[-1])
    x, y = (array.reshape(-1, points.shape[-1]) for array in (points[:, :-lag], points[:, lag:]))
    c00, c11, c01 = (m.T @ n / len(x) for m, n in ((x, x), (y, y), (x, y)))
    cov = flat.T @ flat / len(flat)
    _, pca = eigh(cov)
    _, tica = eigh((c01 + c01.T) / 2, (c00 + c11) / 2)

    def inverse_sqrt(c):
        eigenvalues, vectors = eigh(c)
        return (vectors / np.sqrt(eigenvalues)) @ vectors.T

    left, right = inverse_sqrt(c00), inverse_sqrt(c11)
    u, _, _ = np.linalg.svd(left @ c01 @ right)
    return {"pca": pca[:, ::-1].T, "tica": tica[:, ::-1].T, "vamp": (left @ u).T}


def risk_grid(system, tasks, histories, beads, horizons):
    identity = np.eye(len(system.A))
    yy = covariance_blocks(system, tasks, horizons, tasks, horizons).diagonal()
    rows = []
    for k in beads:
        for h in histories:
            times = range(1 - h, 1)
            xx_full = covariance_blocks(system, identity, times, identity, times)
            yx_full = covariance_blocks(system, tasks, horizons, identity, times)
            for subset in combinations(range(len(identity)), k):
                indices = (len(identity) * np.arange(h)[:, None] + subset).ravel()
                xx = xx_full[np.ix_(indices, indices)]
                yx = yx_full[:, indices]
                removed = (cho_solve(cho_factor(xx, lower=True), yx.T).T * yx).sum(axis=1)
                rows.append((k, h, subset, 1.0 - removed.reshape(len(horizons), -1) /
                             yy.reshape(len(horizons), -1)))
    return rows


def run_case(name, system, tasks, cfg):
    histories, beads, horizons = (cfg[k] for k in ("histories", "beads", "horizons"))
    exact = risk_grid(system, tasks, histories, beads, horizons)
    grouped = defaultdict(list)
    for row in exact:
        grouped[row[:2]].append(row)
    records, cross, verification = [], [], []
    for (k, history), candidates in grouped.items():
        for i, horizon in enumerate(horizons):
            universal = min(candidates, key=lambda row: row[3][i].mean())
            best = [min(candidates, key=lambda row: row[3][i, task]) for task in range(len(tasks))]
            for j, row in enumerate(best):
                cross.append(dict(mechanism=name, K=k, H=history, horizon_steps=horizon, trained_task=j,
                                  mapping=list(row[2]), normalized_cross_risk=row[3][i].tolist(),
                                  universal_mapping=list(universal[2]), universal_risk=universal[3][i].tolist()))
    for trial in range(cfg["trials"]):
        train = system.simulate(cfg["training_length"], cfg["training_replicas"], cfg["seed"] + trial)
        projections = learning_projections(train, cfg["lag"])
        rng = np.random.default_rng(cfg["seed"] + trial + 7000)
        projections["random"] = np.eye(len(system.A))[rng.permutation(len(system.A))]
        projections["uniform_sensor"] = np.eye(len(system.A))
        for method, projection in projections.items():
            for k, history in grouped:
                for horizon in horizons:
                    _, covariance = conditional_future(system, projection[:k], history, tasks, horizon)
                    baseline = np.diag(covariance) / np.diag(tasks @ system.stationary @ tasks.T)
                    records.extend(dict(mechanism=name, method=method, trial=trial, K=k, H=history,
                                        horizon_steps=horizon, task=j, normalized_risk=float(error))
                                   for j, error in enumerate(baseline))
        history, horizon = histories[-1], horizons[-1]
        paths = system.simulate(history + horizon, cfg["validation_paths"], cfg["seed"] + trial + 10000)
        future = paths[:, -1] @ tasks.T
        for label, mapping in (("full", np.eye(len(system.A))), ("first_two", np.eye(len(system.A))[:2])):
            weights, cov = conditional_future(system, mapping, history, tasks, horizon)
            history_values = (paths[:, :history] @ mapping.T).reshape(len(paths), -1)
            empirical = ((future - history_values @ weights.T)**2).mean(axis=0)
            analytic = cov.diagonal()
            verification.append(dict(mechanism=name, trial=trial, mapping=label,
                                     analytical=analytic.tolist(), empirical=empirical.tolist(),
                                     max_relative_error=float(np.max(abs(empirical / analytic - 1)))))
    return exact, cross, records, verification


def main():
    cfg = tomllib.loads(Path("configs/m1_gaussian.toml").read_text())
    start = time.perf_counter()
    cross, baselines, validation = [], [], []
    outfile = Path("results/M1_gaussian_candidates.csv")
    with outfile.open("w") as handle:
        stream = csv.writer(handle)
        stream.writerow(["mechanism", "K", "H", "input_scalar_count", "subset", "horizon_steps", "task", "normalized_risk"])
        for name, (system, tasks) in mechanisms().items():
            print(name, flush=True)
            exact, x, b, v = run_case(name, system, tasks, cfg)
            cross.extend(x)
            baselines.extend(b)
            validation.extend(v)
            for k, h, subset, errors in exact:
                for i, horizon in enumerate(cfg["horizons"]):
                    for j, value in enumerate(errors[i]):
                        stream.writerow([name, k, h, k * h, " ".join(map(str, subset)), horizon, j, value])
    dump(Path("results/M1_gaussian_summary.json"), {
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "config": cfg, "elapsed_seconds": time.perf_counter() - start, "device": "CPU",
        "precision": "float64", "cross_task": cross, "baselines_with_exact_conditional_decoder": baselines,
        "empirical_validation": validation,
    })


if __name__ == "__main__":
    main()
