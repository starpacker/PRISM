"""P1 oracle: exhaustive mapping × history search on controlled systems.

The oracle answers the design question *before* any proposer is trained:

* is there a measurable gain from choosing the mapping per task (H1)?
* does history substitute for missing spatial modes (H2)?
* does joint (M, H) selection beat fixed-M or fixed-H selection (H3)?
* how much regret does a greedy / beam search incur?

All selection uses validation trajectories only; test trajectories are scored
once, after the choice is frozen.  The metric is a proper score (CRPS of the
generated target path), normalised by the target's own scale.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math

import numpy as np

from prism.v2.synthetic import System


@dataclass(frozen=True)
class Config:
    features: tuple[int, ...]
    H: int

    @property
    def dim(self):
        return len(self.features)

    @property
    def cost(self):
        return self.dim * self.H

    def label(self, system: System):
        names = [system.candidates[i][0] for i in self.features]
        return f"{'+'.join(names)}|H={self.H}"


# --------------------------------------------------------------------------
# Data windows and model
# --------------------------------------------------------------------------


def _windows(F, y, H, L, max_windows=None, stride=1, pairs=None):
    """Return (Z_hist, Y_path, y_start, traj_ids) over all windows.

    ``pairs`` fixes the exact (trajectory, start) list, which lets two
    configurations with different ``H`` be compared window-for-window.
    """
    n_traj, T, _ = F.shape
    zs, ys, starts, tids = [], [], [], []
    if pairs is None:
        pairs = [(t, s) for t in range(n_traj) for s in range(H - 1, T - L, stride)]
    for t, s in pairs:
        zs.append(F[t, s - H + 1:s + 1])
        ys.append(y[t, s + 1:s + L + 1])
        starts.append(y[t, s])
        tids.append(t)
    Z = np.asarray(zs)
    Y = np.asarray(ys)
    starts = np.asarray(starts)
    tids = np.asarray(tids)
    if max_windows and len(Z) > max_windows:
        take = np.linspace(0, len(Z) - 1, max_windows).astype(int)
        Z, Y, starts, tids = Z[take], Y[take], starts[take], tids[take]
    return Z, Y, starts, tids


def _design(Z):
    n, H, d = Z.shape
    return Z.reshape(n, H * d)


def _ridge(X, y, alpha):
    X1 = np.concatenate([X, np.ones((len(X), 1))], axis=1)
    gram = X1.T @ X1
    gram[np.diag_indices_from(gram)] += alpha
    gram[-1, -1] -= alpha            # do not penalise the intercept
    return np.linalg.solve(gram, X1.T @ y)


def _fit(F, y, cfg, alpha=1e-4):
    Z = F[:, :, list(cfg.features)]
    n_traj, T, _ = Z.shape
    rows, nxt = [], []
    for t in range(n_traj):
        for s in range(cfg.H - 1, T - 1):
            rows.append(Z[t, s - cfg.H + 1:s + 1].reshape(-1))
            nxt.append(Z[t, s + 1])
    X = np.asarray(rows)
    Y = np.asarray(nxt)
    coef = _ridge(X, Y, alpha)
    residual = Y - np.concatenate([X, np.ones((len(X), 1))], axis=1) @ coef
    cov = np.atleast_2d(np.cov(residual, rowvar=False)) + 1e-12 * np.eye(cfg.dim)
    flat_z = Z.reshape(-1, cfg.dim)
    flat_y = y.reshape(-1)
    readout = _ridge(flat_z, flat_y, alpha)
    y_resid = flat_y - np.concatenate([flat_z, np.ones((len(flat_z), 1))], axis=1) @ readout
    y_var = max(float(np.var(y_resid)), 1e-12)
    return coef, cov, readout, y_var


def _predict(F, y, cfg, model, L, max_windows=None, pairs=None):
    """Exact mean/std of the linear-Gaussian predictive for a free rollout.

    The VAR transition and the same-time readout are both linear-Gaussian, so
    the predictive distribution of ``y_{s+k}`` is Gaussian with an analytically
    propagated covariance.  This removes Monte-Carlo noise from model selection
    while still scoring a *generated* multi-step path (no teacher forcing).
    """
    coef, cov, readout, y_var = model
    Z, Y, y_start, tids = _windows(F, y, cfg.H, L, max_windows=max_windows,
                                   pairs=pairs)
    Z = Z[:, :, list(cfg.features)]
    n = len(Z)
    d, H = cfg.dim, cfg.H
    A = coef[: H * d]                       # (H*d, d) row-vector transition
    b = coef[-1]                            # (d,)
    r = readout[:d]                         # (d,)
    r0 = float(readout[-1])
    m = Z.reshape(n, H * d)                 # history is observed → zero covariance
    C = np.zeros((n, H * d, H * d))
    mean = np.empty((n, L))
    std = np.empty((n, L))
    keep = (H - 1) * d
    for k in range(L):
        mz = m @ A + b                                      # (n, d)
        Cz = np.einsum("ji,njk,kl->nil", A, C, A) + cov      # (n, d, d)
        mean[:, k] = mz @ r + r0
        std[:, k] = np.sqrt(
            np.maximum(np.einsum("i,nij,j->n", r, Cz, r) + y_var, 1e-12))
        if k == L - 1:
            break
        cross = np.einsum("nij,jk->nik", C[:, d:, :], A)     # (n, keep, d)
        C = np.concatenate([
            np.concatenate([C[:, d:, d:], cross], axis=2),
            np.concatenate([np.swapaxes(cross, 1, 2), Cz], axis=2),
        ], axis=1)
        m = np.concatenate([m[:, d:], mz], axis=1)
    return mean, std, Y, y_start, tids


_SQRT2 = math.sqrt(2.0)
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _crps_gaussian(mean, std, truth):
    """Closed-form CRPS for Gaussian predictive: proper and deterministic."""
    from scipy.special import ndtr

    z = (truth - mean) / std
    cdf = ndtr(z)
    pdf = _INV_SQRT_2PI * np.exp(-0.5 * z * z)
    return std * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - _INV_SQRT_PI)


def _score(F, y, cfg, model, L, max_windows=900, pairs=None):
    mean, std, Y, y_start, tids = _predict(F, y, cfg, model, L,
                                           max_windows=max_windows, pairs=pairs)
    crps = _crps_gaussian(mean, std, Y)          # (n, L)
    per_window = crps.mean(axis=1)
    mse = ((mean - Y) ** 2).mean()
    persist = np.abs(Y - y_start[:, None]).mean()
    return {"crps": float(per_window.mean()), "mse": float(mse),
            "persistence": float(persist), "per_window": per_window,
            "tids": tids, "n_windows": len(per_window),
            "mean": mean, "std": std, "truth": Y, "start": y_start}


# --------------------------------------------------------------------------
# Search strategies
# --------------------------------------------------------------------------


def candidate_configs(system: System, H_options):
    for size in range(1, system.max_dim + 1):
        for subset in combinations(range(len(system.candidates)), size):
            for H in H_options:
                yield Config(subset, H)




def _evaluate(system, train, val, cfg, L, max_windows):
    model = _fit(train["features"], train["target"], cfg)
    s = _score(val["features"], val["target"], cfg, model, L, max_windows=max_windows)
    return s["crps"], cfg, model


def exhaustive(system, train, val, H_options, L, max_windows):
    best = None
    records = []
    for cfg in candidate_configs(system, H_options):
        crps, cfg, model = _evaluate(system, train, val, cfg, L, max_windows)
        records.append({"config": cfg.label(system), "features": list(cfg.features),
                        "dim": cfg.dim, "H": cfg.H, "cost": cfg.cost, "val_crps": crps})
        if best is None or crps < best[0]:
            best = (crps, cfg, model)
    return best, records


def greedy(system, train, val, H_options, L, max_windows):
    chosen = ()
    best = None
    while len(chosen) < system.max_dim:
        options = []
        for i in range(len(system.candidates)):
            if i in chosen:
                continue
            for H in H_options:
                cfg = Config(tuple(sorted(chosen + (i,))), H)
                crps, cfg, model = _evaluate(system, train, val, cfg, L, max_windows)
                options.append((crps, cfg, model))
        if not options:
            break
        crps, cfg, model = min(options, key=lambda x: x[0])
        if best is not None and crps >= best[0] - 1e-6:
            break
        best = (crps, cfg, model)
        chosen = cfg.features
    return best


def beam(system, train, val, H_options, L, max_windows, width=4):
    frontier = [()]
    best = None
    for _ in range(system.max_dim):
        options = []
        seen = set()
        for chosen in frontier:
            for i in range(len(system.candidates)):
                if i in chosen:
                    continue
                subset = tuple(sorted(chosen + (i,)))
                if subset in seen:
                    continue
                seen.add(subset)
                for H in H_options:
                    cfg = Config(subset, H)
                    crps, cfg, model = _evaluate(system, train, val, cfg, L, max_windows)
                    options.append((crps, cfg, model))
        if not options:
            break
        options.sort(key=lambda x: x[0])
        if best is None or options[0][0] < best[0]:
            best = options[0]
        frontier = [cfg.features for _, cfg, _ in options[:width]]
    return best


def sequential(system, train, val, H_options, L, max_windows):
    """Fix the mapping at H=1, then choose H for it (v1-style staging)."""
    m_best = None
    for size in range(1, system.max_dim + 1):
        for subset in combinations(range(len(system.candidates)), size):
            cfg = Config(subset, 1)
            crps, cfg, model = _evaluate(system, train, val, cfg, L, max_windows)
            if m_best is None or crps < m_best[0]:
                m_best = (crps, cfg, model)
    cfg0 = m_best[1]
    h_best = None
    for H in H_options:
        cfg = Config(cfg0.features, H)
        crps, cfg, model = _evaluate(system, train, val, cfg, L, max_windows)
        if h_best is None or crps < h_best[0]:
            h_best = (crps, cfg, model)
    return h_best


def fixed_hand(system, train, val, H_options, L, max_windows):
    subset = tuple(range(min(system.m, system.max_dim)))
    best = None
    for H in H_options:
        cfg = Config(subset, H)
        crps, cfg, model = _evaluate(system, train, val, cfg, L, max_windows)
        if best is None or crps < best[0]:
            best = (crps, cfg, model)
    return best


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def _regret(score, oracle, persistence):
    denom = persistence - oracle
    if denom <= 1e-9:
        return float("nan")
    return float((score - oracle) / denom)


def _frontier(records):
    best = {}
    for r in records:
        key = r["cost"]
        if key not in best or r["val_crps"] < best[key]["val_crps"]:
            best[key] = r
    return [best[k] for k in sorted(best)]


def _bootstrap_mean(values, tids, rng, n_boot=2000):
    groups = {t: values[tids == t] for t in np.unique(tids)}
    keys = list(groups)
    stats = []
    for _ in range(n_boot):
        pick = rng.choice(keys, size=len(keys), replace=True)
        stats.append(np.concatenate([groups[k] for k in pick]).mean())
    return float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))


def _paired_bootstrap(a, b, tids, rng, n_boot=2000):
    """Paired over trajectories: P(a - b) with 95% interval."""
    groups = {t: (a[tids == t], b[tids == t]) for t in np.unique(tids)}
    keys = list(groups)
    stats = []
    for _ in range(n_boot):
        pick = rng.choice(keys, size=len(keys), replace=True)
        stats.append(np.concatenate([groups[k][0] - groups[k][1] for k in pick]).mean())
    return float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))


def _split(data, n_traj, holdout):
    """Split along trajectories.  Targets are nested one level deeper."""
    n = n_traj - 2 * holdout

    def cut(v, sl):
        if isinstance(v, dict):
            return {k: cut(x, sl) for k, x in v.items()}
        return v[sl]

    a, b, c = slice(0, n), slice(n, n + holdout), slice(n + holdout, None)
    return ({k: cut(v, a) for k, v in data.items()},
            {k: cut(v, b) for k, v in data.items()},
            {k: cut(v, c) for k, v in data.items()})


def _with_task(data, task):
    if "targets" in data:
        return {"features": data["features"], "target": data["targets"][task]}
    return data


def run_system(system, task=None, L=8, H_options=(1, 2, 4, 8), n_traj=40,
               n_steps=260, seed=20261127, search_windows=500):
    """Exhaustive oracle for one task, plus cheap search baselines."""
    from prism.v2.synthetic import dataset

    task = task if task is not None else system.target_name
    holdout = max(1, math.ceil(n_traj / 8))
    data = _with_task(dataset(system, task=task, n_traj=n_traj, n_steps=n_steps,
                              seed=seed), task)
    train, val, test = _split(data, n_traj, holdout)
    (val_crps, cfg, model), records = exhaustive(system, train, val, H_options, L,
                                                 search_windows)
    strategies = {
        "greedy": greedy(system, train, val, H_options, L, search_windows),
        "beam4": beam(system, train, val, H_options, L, search_windows),
        "sequential": sequential(system, train, val, H_options, L, search_windows),
        "fixed_hand": fixed_hand(system, train, val, H_options, L, search_windows),
    }
    out = {"system": system.name, "task": task, "note": system.note,
           "budget": {"max_dim": system.max_dim, "H_options": list(H_options), "L": L},
           "n_traj": {"train": n_traj - 2 * holdout, "val": holdout, "test": holdout},
           "n_configs": len(records), "oracle": None, "strategies": {},
           "frontier": _frontier(records), "probes": []}

    s = _score(test["features"], test["target"], cfg, model, L, max_windows=10_000)
    lo, hi = _bootstrap_mean(s["per_window"], s["tids"], np.random.default_rng(seed + 4))
    # Per-window persistence CRPS: a point forecast (std=0) scored with CRPS is
    # just |y_start - Y|, so this is exactly the baseline the scalar uses.
    persist_pw = np.abs(s["truth"] - s["start"][:, None]).mean(axis=1)
    g_lo, g_hi = _paired_bootstrap(persist_pw, s["per_window"], s["tids"],
                                   np.random.default_rng(seed + 5))
    out["oracle"] = {"config": cfg.label(system), "features": list(cfg.features),
                     "H": cfg.H, "dim": cfg.dim, "cost": cfg.cost,
                     "val_crps": val_crps, "test_crps": s["crps"],
                     "test_crps_ci": [lo, hi], "test_mse": s["mse"],
                     "persistence_crps": s["persistence"],
                     "improvement": float(s["persistence"] - s["crps"]),
                     "gain_ci": [g_lo, g_hi]}
    for name, (v, c, m) in strategies.items():
        st = _score(test["features"], test["target"], c, m, L, max_windows=10_000)
        st_lo, st_hi = _bootstrap_mean(st["per_window"], st["tids"],
                                       np.random.default_rng(seed + 6))
        out["strategies"][name] = {
            "config": c.label(system), "H": c.H, "dim": c.dim, "cost": c.cost,
            "val_crps": v, "test_crps": st["crps"], "test_crps_ci": [st_lo, st_hi],
            "regret": _regret(st["crps"], s["crps"], s["persistence"]),
            "improvement": float(st["persistence"] - st["crps"]),
            "excess_vs_oracle": float(st["crps"] - s["crps"]),
        }
    # Probe 1: best single coordinate at the oracle's H (value of dim vs history).
    single = None
    for i in range(len(system.candidates)):
        c = Config((i,), cfg.H)
        m = _fit(train["features"], train["target"], c)
        crps = _score(test["features"], test["target"], c, m, L,
                      max_windows=10_000)["crps"]
        if single is None or crps < single[0]:
            single = (crps, c)
    # Probe 2: oracle mapping at H=1 (value of history for that mapping).
    c1 = Config(cfg.features, 1)
    crps_h1 = _score(test["features"], test["target"], c1, _fit(train["features"],
                     train["target"], c1), L, max_windows=10_000)["crps"]
    out["probes"] = [
        {"name": f"single_coord_at_H{cfg.H}", "config": single[1].label(system),
         "test_crps": single[0], "excess_vs_oracle": float(single[0] - s["crps"])},
        {"name": "oracle_mapping_at_H1", "config": c1.label(system),
         "test_crps": crps_h1, "excess_vs_oracle": float(crps_h1 - s["crps"])},
    ]
    return out


def run_family(system, L=8, H_options=(1, 2, 4, 8), n_traj=40, n_steps=260,
               seed=20261127, search_windows=500, shared_H=None):
    """H1 test: per-task mapping vs one shared mapping on the same observables.

    Both arms use validation scores computed on the *same* held-out trajectories
    and the *same* candidate space; the only difference is whether the mapping
    may depend on the task.
    """
    from prism.v2.synthetic import dataset_all

    holdout = max(1, math.ceil(n_traj / 8))
    data = dataset_all(system, n_traj=n_traj, n_steps=n_steps, seed=seed)
    train, val, test = _split(data, n_traj, holdout)
    H_opts = H_options if shared_H is None else (shared_H,)

    per_task = {}
    val_matrix = {}                     # config -> {task: val_crps}
    for task in system.tasks:
        tr = _with_task(train, task)
        va = _with_task(val, task)
        best = None
        for cfg in candidate_configs(system, H_opts):
            model = _fit(tr["features"], tr["target"], cfg)
            crps = _score(va["features"], va["target"], cfg, model, L,
                          max_windows=search_windows)["crps"]
            val_matrix.setdefault(cfg.label(system), {})[task] = crps
            if best is None or crps < best[0]:
                best = (crps, cfg, model)
        per_task[task] = best

    labels = list(val_matrix)
    shared_label = min(labels, key=lambda k: np.mean(list(val_matrix[k].values())))
    cfgs = {cfg.label(system): cfg for cfg in candidate_configs(system, H_opts)}
    shared_cfg = cfgs[shared_label]

    test_rows = {}
    H_max = max(H_opts)
    for task in system.tasks:
        te = _with_task(test, task)
        per_cfg = per_task[task][1]
        m_per = _fit(train["features"], _with_task(train, task)["target"], per_cfg)
        m_shared = _fit(train["features"], _with_task(train, task)["target"], shared_cfg)
        pairs = [(t, s) for t in range(len(te["target"]))
                 for s in range(H_max - 1, te["target"].shape[1] - L)]
        sp = _score(te["features"], te["target"], per_cfg, m_per, L,
                    pairs=pairs)
        ss = _score(te["features"], te["target"], shared_cfg, m_shared, L,
                    pairs=pairs)
        # CI must be on the same quantity as ``gain_per_task`` below:
        # shared - per-task CRPS (positive = the task-specific mapping wins).
        lo, hi = _paired_bootstrap(ss["per_window"], sp["per_window"], sp["tids"],
                                   np.random.default_rng(seed + 7))
        test_rows[task] = {
            "per_task": {"config": per_cfg.label(system), "val_crps": per_task[task][0],
                         "test_crps": sp["crps"], "per_window": sp["per_window"]},
            "shared": {"config": shared_label, "val_crps": val_matrix[shared_label][task],
                       "test_crps": ss["crps"], "per_window": ss["per_window"]},
            "gain_per_task": float(ss["crps"] - sp["crps"]),
            "paired_ci": [lo, hi],
            "persistence": sp["persistence"],
            "tids": sp["tids"],
        }

    chosen = {t: per_task[t][1].label(system) for t in system.tasks}
    return {
        "system": system.name, "tasks": list(system.tasks), "note": system.note,
        "chosen_per_task": chosen,
        "distinct_mappings": len(set(chosen.values())),
        "shared_config": shared_label,
        "shared_selected_by": "mean validation CRPS across tasks",
        "rows": {t: {k: v for k, v in r.items() if k not in {"per_window", "tids"}}
                 for t, r in test_rows.items()},
        "mean_gain_per_task": float(np.mean([r["gain_per_task"] for r in test_rows.values()])),
        "n_configs": len(labels),
    }


def run_rotation(system, task=None, L=8, H_options=(1, 2, 4, 8), n_traj=40,
                 n_steps=260, seed=20261127, search_windows=500, rot_seed=0):
    """Canonical basis vs a random orthogonal basis of the same observables.

    P1 anti-index-shortcut control (design v2.0 §10).  The candidate library,
    tasks, budget and split are identical; only the coordinate basis differs,
    so a target that was exactly one coordinate is now a dense mixture.
    A score that survives rotation was earned from the data, not from the
    index of a privileged coordinate.
    """
    from prism.v2.synthetic import rotated

    base = run_system(system, task=task, L=L, H_options=H_options, n_traj=n_traj,
                      n_steps=n_steps, seed=seed, search_windows=search_windows)
    rot_sys = rotated(system, seed=rot_seed)
    rot = run_system(rot_sys, task=task, L=L, H_options=H_options, n_traj=n_traj,
                     n_steps=n_steps, seed=seed, search_windows=search_windows)
    return {
        "system": system.name,
        "task": base["task"],
        "basis_seed": rot_seed,
        "canonical": {"config": base["oracle"]["config"],
                      "test_crps": base["oracle"]["test_crps"],
                      "gain_ci": base["oracle"]["gain_ci"],
                      "persistence": base["oracle"]["persistence_crps"]},
        "rotated": {"config": rot["oracle"]["config"],
                    "test_crps": rot["oracle"]["test_crps"],
                    "gain_ci": rot["oracle"]["gain_ci"],
                    "persistence": rot["oracle"]["persistence_crps"]},
        "crps_inflation": float(rot["oracle"]["test_crps"]
                                - base["oracle"]["test_crps"]),
        "relative_inflation": (float(rot["oracle"]["test_crps"]
                                     / base["oracle"]["test_crps"])
                               if base["oracle"]["test_crps"] > 0 else None),
        "rotated_still_beats_persistence": rot["oracle"]["gain_ci"][0] > 0,
    }
