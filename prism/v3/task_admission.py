"""Outcome-blind admission of hard tasks, certified on training clusters only.

A task family is admitted for Proposer training only when the choice of retained
variables can matter. Four gates are evaluated on training-cluster summaries:

* ``budget``     the direct AST translation does not fit the byte budget, so the layout is a real choice
* ``gap``        a full-history probe beats the strongest target history by a registered NLL margin
* ``gain``       a training-time finite search finds a layout that beats the same-byte target history
* ``retention``  the strongest propagator keeps a registered fraction of the representation gain

Thresholds live in :class:`Contract`, are hashed, and are frozen before any family is scored.
Coverage is counted in independent clusters, never in windows.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json

import numpy as np

ADMIT = "ADMIT"
ENGINE_LIMITED = "ENGINE_LIMITED"
REJECT = "REJECT"
INSUFFICIENT = "INSUFFICIENT"


@dataclass(frozen=True)
class Contract:
    min_clusters: int = 30
    min_event_clusters: int = 10
    gap_margin_nats: float = 0.02
    gain_margin: float = 0.01
    retention_floor: float = 0.5
    alpha: float = 0.05
    n_boot: int = 2000
    seed: int = 20261130

    def __post_init__(self):
        if self.min_clusters < 2 or self.min_event_clusters < 1 or self.n_boot < 100:
            raise ValueError("coverage floors or bootstrap size too small")
        if not (self.gap_margin_nats > 0 and self.gain_margin > 0):
            raise ValueError("margins must be positive")
        if not 0 < self.retention_floor <= 1 or not 0 < self.alpha < 0.5:
            raise ValueError("retention floor or alpha out of range")

    def digest(self):
        return sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


def cluster_means(values, clusters):
    """Equal-weight per-cluster means. Non-finite windows are dropped and counted by the caller."""
    values, clusters = np.asarray(values, dtype=float), np.asarray(clusters)
    if values.shape != clusters.shape or values.ndim != 1:
        raise ValueError("values and clusters must be matching vectors")
    keep = np.isfinite(values)
    names, codes = np.unique(clusters[keep], return_inverse=True)
    if not len(names):
        return names, np.empty(0)
    sums = np.bincount(codes, weights=values[keep], minlength=len(names))
    return names, sums / np.bincount(codes, minlength=len(names))


def cluster_interval(values, clusters, contract: Contract):
    """Cluster-bootstrap mean and percentile interval. Returns (mean, low, high, n_clusters)."""
    _, means = cluster_means(values, clusters)
    n = len(means)
    if n < 2:
        return float("nan"), float("nan"), float("nan"), n
    rng = np.random.default_rng(contract.seed)
    boots = means[rng.integers(0, n, size=(contract.n_boot, n))].mean(axis=1)
    low, high = np.quantile(boots, [contract.alpha / 2, 1 - contract.alpha / 2])
    return float(means.mean()), float(low), float(high), n


def gate_budget(direct_bytes, budget_bytes):
    """Fraction of queries whose direct AST translation exceeds the budget."""
    direct = np.asarray(direct_bytes, dtype=float)
    if direct.size == 0 or not np.isfinite(direct).all() or budget_bytes <= 0:
        raise ValueError("invalid direct-translation sizes or budget")
    return float((direct > budget_bytes).mean())


def gate_gap(nll_target, nll_full, clusters, contract: Contract):
    """Closure gap: NLL(target history) - NLL(full history), lower interval bound against the margin."""
    delta = np.asarray(nll_target, dtype=float) - np.asarray(nll_full, dtype=float)
    mean, low, high, n = cluster_interval(delta, clusters, contract)
    return dict(mean=mean, low=low, high=high, clusters=n, passed=bool(n >= 2 and low >= contract.gap_margin_nats))


def gate_gain(score_target, score_search, clusters, contract: Contract):
    """Searched layout beats the same-byte target history. Scores are lower-is-better risks."""
    delta = np.asarray(score_target, dtype=float) - np.asarray(score_search, dtype=float)
    mean, low, high, n = cluster_interval(delta, clusters, contract)
    return dict(mean=mean, low=low, high=high, clusters=n, passed=bool(n >= 2 and low >= contract.gain_margin))


def gate_retention(gain_representation, gain_rollout, clusters, contract: Contract):
    """Share of the representation gain that survives free rollout with the strongest propagator."""
    rep, roll = np.asarray(gain_representation, dtype=float), np.asarray(gain_rollout, dtype=float)
    _, rep_mean = cluster_means(rep, np.asarray(clusters))
    _, roll_mean = cluster_means(roll, np.asarray(clusters))
    if len(rep_mean) != len(roll_mean) or not len(rep_mean) or rep_mean.mean() <= 0:
        return dict(ratio=float("nan"), passed=False, clusters=len(rep_mean))
    ratio = float(roll_mean.mean() / rep_mean.mean())
    return dict(ratio=ratio, passed=bool(ratio >= contract.retention_floor), clusters=len(rep_mean))


def decide(coverage, gates):
    """Combine gates into one status. Missing evidence is INSUFFICIENT, never a silent pass.

    ``coverage`` holds ``clusters`` and ``event_clusters``. ``gates`` holds the four gate results,
    or ``None`` for a gate that was not run.
    """
    contract = gates["contract"]
    if coverage["clusters"] < contract.min_clusters or coverage["event_clusters"] < contract.min_event_clusters:
        return INSUFFICIENT, "coverage below the registered floor"
    if gates["budget"] is None or gates["budget"] <= 0:
        return REJECT, "direct translation already fits the budget"
    if gates["gap"] is None or gates["gain"] is None:
        return INSUFFICIENT, "gap or gain gate not run"
    if not gates["gap"]["passed"]:
        return REJECT, "target history is sufficient"
    if not gates["gain"]["passed"]:
        return REJECT, "no searched layout beats the same-byte target history"
    if gates["retention"] is None:
        return INSUFFICIENT, "propagator retention not run"
    if not gates["retention"]["passed"]:
        return ENGINE_LIMITED, "representation gain is not kept by the strongest propagator"
    return ADMIT, "all four gates passed"
