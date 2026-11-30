"""Controlled synthetic systems for the P1 oracle (design v2.0 §10).

Each system separates three things that the real project also separates:

* ``X`` — the observable coordinates a mapping is allowed to see,
* ``targets`` — one or more scientific questions over the *same* observables,
* ``candidates`` — the legal feature library, each a deterministic function of
  ``X`` (never of hidden state, never of the target).

Pairing several tasks on one generator is what makes the "task-conditioned
mapping" hypothesis falsifiable: a single fixed mapping cannot be optimal for
all tasks defined on the same trajectory ensemble.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class System:
    name: str
    m: int
    max_dim: int
    candidates: tuple[tuple[str, str], ...]   # (feature name, recipe)
    simulate: object                          # (rng, n_steps) -> (X, {task: y})
    tasks: tuple[str, ...]
    note: str = ""

    @property
    def target_name(self):
        return self.tasks[0]


def _ou(rng, n, rate, scale=1.0):
    x = np.empty(n)
    x[0] = rng.normal(0, scale)
    noise = rng.normal(0, scale * np.sqrt(1 - rate ** 2), n)
    for t in range(1, n):
        x[t] = rate * x[t - 1] + noise[t]
    return x


def _oscillator(rng, n, omega, gamma, dt=0.05, scale=0.3):
    """Damped harmonic oscillator, positions observed, velocities hidden."""
    q = np.empty(n)
    v = np.empty(n)
    q[0], v[0] = rng.normal(0, scale), rng.normal(0, scale)
    for t in range(1, n):
        a = -omega ** 2 * q[t - 1] - gamma * v[t - 1]
        v[t] = v[t - 1] + dt * a + rng.normal(0, 0.02)
        q[t] = q[t - 1] + dt * v[t]
    return q


# --------------------------------------------------------------------------
# Recipes operate on the observed coordinate matrix X
# --------------------------------------------------------------------------


def _feature(recipe: str, X: np.ndarray) -> np.ndarray:
    if recipe.startswith("x") and recipe[1:].isdigit():
        return X[:, int(recipe[1:])]
    if recipe.startswith("sum"):
        i, j = map(int, recipe[3:].split(","))
        return X[:, i] + X[:, j]
    if recipe.startswith("diff"):
        i, j = map(int, recipe[4:].split(","))
        return X[:, i] - X[:, j]
    if recipe.startswith("prod"):
        i, j = map(int, recipe[4:].split(","))
        return X[:, i] * X[:, j]
    if recipe.startswith("tanhprod"):
        i, j = map(int, recipe[8:].split(","))
        return np.tanh(2 * X[:, i] * X[:, j])
    if recipe == "mean":
        return X.mean(axis=1)
    raise ValueError(f"unknown feature recipe {recipe!r}")


def features(system: System, X: np.ndarray) -> np.ndarray:
    return np.stack([_feature(recipe, X) for _, recipe in system.candidates], axis=1)


# --------------------------------------------------------------------------
# Generators.  Each returns (X, targets) over the same observable ensemble.
# --------------------------------------------------------------------------


def ou_modes(rng, n):
    rates = (0.95, 0.8, 0.5, 0.2)
    X = np.stack([_ou(rng, n, r) for r in rates], axis=1)
    return X, {
        "slow": X[:, 3],
        "combo": X[:, 0] + X[:, 1],
        "middle_diff": X[:, 1] - X[:, 2],
        "product01": np.tanh(2 * X[:, 0] * X[:, 1]),
    }


def hidden_slow(rng, n):
    s = _ou(rng, n, 0.995)
    fast = np.stack([_ou(rng, n, 0.4) for _ in range(3)], axis=1)
    X = s[:, None] + 0.6 * fast
    return X, {"latent": s}


def coupled_oscillator(rng, n):
    slow = _oscillator(rng, n, omega=0.8, gamma=0.02)
    fast = _oscillator(rng, n, omega=6.0, gamma=0.05)
    X = np.stack([slow, fast], axis=1)
    return X, {"slow_position": slow}


def xor_gate(rng, n):
    a, b = _ou(rng, n, 0.9), _ou(rng, n, 0.9)
    X = np.stack([a, b], axis=1)
    return X, {"signed_product": np.tanh(2 * a * b)}


def unobservable_driver(rng, n):
    X = np.stack([_ou(rng, n, 0.7), _ou(rng, n, 0.5)], axis=1)
    return X, {"independent_driver": _ou(rng, n, 0.98)}


def budget_three(rng, n):
    X = np.stack([_ou(rng, n, 0.85), _ou(rng, n, 0.6), _ou(rng, n, 0.35)], axis=1)
    return X, {"sum_of_three": X.sum(axis=1)}


SYSTEMS = {
    "ou_modes": System(
        "ou_modes", 4, 2,
        (("x0", "x0"), ("x1", "x1"), ("x2", "x2"), ("x3", "x3"),
         ("sum01", "sum0,1"), ("diff01", "diff0,1"), ("diff12", "diff1,2"),
         ("tanh01", "tanhprod0,1")),
        ou_modes, ("slow", "combo", "middle_diff", "product01"),
        "independent OU modes; with max_dim=2 the four tasks need different "
        "subsets, so one mapping cannot serve all of them",
    ),
    "hidden_slow": System(
        "hidden_slow", 3, 3,
        (("x0", "x0"), ("x1", "x1"), ("x2", "x2"), ("mean", "mean"),
         ("diff01", "diff0,1"), ("diff02", "diff0,2")),
        hidden_slow, ("latent",),
        "one slow latent behind three noisy observations; no mapping sees it",
    ),
    "oscillator": System(
        "oscillator", 2, 2,
        (("x0", "x0"), ("x1", "x1"), ("sum", "sum0,1"), ("diff", "diff0,1")),
        coupled_oscillator, ("slow_position",),
        "positions observed, velocities hidden; rollout must infer velocity",
    ),
    "xor_gate": System(
        "xor_gate", 2, 3,
        (("x0", "x0"), ("x1", "x1"), ("prod", "prod0,1"), ("tanhprod", "tanhprod0,1"),
         ("sum", "sum0,1"), ("diff", "diff0,1")),
        xor_gate, ("signed_product",),
        "target is a product; single coordinates carry almost no information",
    ),
    "unobservable": System(
        "unobservable", 2, 2,
        (("x0", "x0"), ("x1", "x1"), ("prod", "prod0,1"), ("sum", "sum0,1")),
        unobservable_driver, ("independent_driver",),
        "negative control: the target has no information in the observable",
    ),
    "budget_three": System(
        "budget_three", 3, 2,
        (("x0", "x0"), ("x1", "x1"), ("x2", "x2")),
        budget_three, ("sum_of_three",),
        "budget lower than the number of required modes",
    ),
}


def rotated(system: System, seed: int = 0) -> System:
    """Same tasks on a random orthogonal basis of the observables.

    This is the P1 anti-index-shortcut control (design v2.0 §10: "用随机坐标
    嵌入及旋转测试，防止 model 学固定索引").  After rotation no target is a
    single coordinate any more — a target that was exactly ``x3`` is now a
    dense mixture — so any method that scores well must combine coordinates
    rather than pick a privileged index.  The gap to the canonical basis is
    therefore an upper bound on the part of the score that came from
    index alignment.
    """
    rng = np.random.default_rng(seed + 10_007)
    Q, _ = np.linalg.qr(rng.normal(size=(system.m, system.m)))

    def simulate(r, n):
        X, targets = system.simulate(r, n)
        return X @ Q, targets

    # Keep the *same* recipes and therefore the same hypothesis class; only the
    # basis changes.  Any target that was a single coordinate is now a dense
    # mixture, so a method exploiting index identity loses its advantage.
    return System(f"{system.name}@rot", system.m, system.max_dim,
                  system.candidates, simulate, system.tasks,
                  note=f"{system.note} [random orthogonal basis, seed={seed}]")


def dataset(system: System, *, task: str | None = None, n_traj: int = 40,
            n_steps: int = 260, seed: int = 20261127) -> dict:
    """Simulate independent trajectories; return features and one target series.

    The same seed and generator reproduce the identical observables for every
    task, so cross-task comparisons are paired by construction.
    """
    if task is not None and task not in system.tasks:
        raise KeyError(f"{system.name} has no task {task!r}")
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for _ in range(n_traj):
        X, targets = system.simulate(rng, n_steps)
        Xs.append(features(system, X))
        ys.append(targets[system.target_name if task is None else task])
    return {"features": np.stack(Xs), "target": np.stack(ys)}


def dataset_all(system: System, *, n_traj: int = 40, n_steps: int = 260,
                seed: int = 20261127) -> dict:
    """Return all task targets from the same trajectories (paired comparisons)."""
    rng = np.random.default_rng(seed)
    Xs = []
    collected = {t: [] for t in system.tasks}
    for _ in range(n_traj):
        X, targets = system.simulate(rng, n_steps)
        Xs.append(features(system, X))
        for t in system.tasks:
            collected[t].append(targets[t])
    return {"features": np.stack(Xs),
            "targets": {t: np.stack(v) for t, v in collected.items()}}