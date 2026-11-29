"""MDCATH-G4 v2: region-tied summaries, gap gate and wrong-region gate on stored windows."""

from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict

from prism.v3 import task_admission as ta
from scripts import v3_g4_gap_gate as v1

SPEC = Path("results/v3/task_admission_v1/g4_label_spec_v2.json")
OUT = Path("results/v3/task_admission_v1/g4_region_gate_v2.json")
REGION = ("seg1", "seg2", "t0", "t1", "t2")


def check_spec():
    spec = json.loads(SPEC.read_bytes())
    if spec["version"] != 2 or spec["contract_digest"] != ta.Contract().digest():
        raise ValueError("G4 v2 spec or contract changed")
    return spec


def columns(_, source):
    return [v for name in REGION for v in source["history"][name]]


def matrix(rows, partners, arm):
    base = v1.design(rows, False)
    if arm == "target":
        return base
    own = np.array([columns(r, r) for r in rows])
    if arm == "wrong":
        own = np.array([columns(r, p) for r, p in zip(rows, partners, strict=True)])
    return np.column_stack((base, own, np.isnan(own[:, ::v1.HISTORY]).astype(float)))


def main():
    check_spec()
    start = perf_counter()
    contract = ta.Contract()
    with gzip.open(v1.RAW, "rt") as stream:
        doc = json.load(stream)
    rows = [r for r in doc["rows"] if np.isfinite(r["y"])]
    index = defaultdict(dict)
    for r in rows:
        index[(r["system"], r["replica"], r["origin"])][tuple(r["pair"])] = r
    # partner: the other chosen pair of the same group, replica and origin
    paired = []
    for r in rows:
        others = [v for k, v in index[(r["system"], r["replica"], r["origin"])].items() if k != tuple(r["pair"])]
        if others:
            paired.append((r, others[0]))
    clusters_all = np.array([r["cluster"] for r in rows])
    clusters_pair = np.array([r["cluster"] for r, _ in paired])
    own_loss = _run(rows, clusters_all, contract, ("target", "own"))
    subset_rows = [r for r, _ in paired]
    partners = [p for _, p in paired]
    sub_loss = _run(subset_rows, clusters_pair, contract, ("target", "own", "wrong"), partners)
    y = np.array([r["y"] for r in rows])
    cover_all = dict(clusters=len(set(clusters_all)), event_clusters=len(set(clusters_all[y <= .75])))
    ys = np.array([r["y"] for r in subset_rows])
    cover_sub = dict(clusters=len(set(clusters_pair)), event_clusters=len(set(clusters_pair[ys <= .75])))
    gap = ta.gate_gap(own_loss["target"], own_loss["own"], clusters_all, contract)
    gap_sub = ta.gate_gap(sub_loss["target"], sub_loss["own"], clusters_pair, contract)
    region = ta.gate_region(sub_loss["wrong"], sub_loss["own"], clusters_pair, contract)
    status = ta.decide(cover_sub, dict(contract=contract, budget=None, gap=gap_sub, gain=None, region=region, retention=None))
    OUT.write_text(json.dumps(dict(
        task="MDCATH-G4 v2, region-tied summaries", commit=v1.expansion.io.support.git("rev-parse", "HEAD"),
        spec_sha256=sha256(SPEC.read_bytes()).hexdigest(), windows_all=len(rows), windows_two_pairs=len(subset_rows),
        coverage_all=cover_all, coverage_two_pairs=cover_sub,
        mean_nll_all={a: float(np.mean(v)) for a, v in own_loss.items()},
        mean_nll_two_pairs={a: float(np.mean(v)) for a, v in sub_loss.items()},
        gap_all_windows=gap, gap_two_pair_windows=gap_sub, region=region, status=list(status),
        not_run=["budget", "gain", "retention"], wall_s=perf_counter() - start,
        caveat="Retrospective: the v1 gap was seen first. The wrong-region control is the group's other pair, with "
               "different edge counts and distances, so a pass overstates region specificity."), indent=2) + "\n")
    print(status, "\n all", gap, "\n pairs", gap_sub, "\n region", region)


def _run(rows, clusters, contract, arms, partners=None):
    partners = partners or [None] * len(rows)
    y = np.array([r["y"] for r in rows])
    names = np.unique(clusters)
    order = np.random.default_rng(contract.seed).permutation(len(names))
    fold_of = dict(zip(names, order % v1.FOLDS))
    fold = np.array([fold_of[c] for c in clusters])
    x = {a: matrix(rows, partners, a) for a in arms}
    loss = {a: np.full(len(rows), np.nan) for a in arms}
    for k in range(v1.FOLDS):
        train, held = fold != k, fold == k
        for arm, m in x.items():
            model = HistGradientBoostingRegressor(**v1.MODEL).fit(m[train], y[train])
            inner = cross_val_predict(HistGradientBoostingRegressor(**v1.MODEL), m[train], y[train],
                                      groups=clusters[train], cv=GroupKFold(3))
            variance = max(float(np.mean((y[train] - inner) ** 2)), 1e-6)
            loss[arm][held] = v1.nll(y[held], np.clip(model.predict(m[held]), 0., 1.), variance)
    return loss


if __name__ == "__main__":
    main()
