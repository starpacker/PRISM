"""Leave-cluster-out admission pass for the T16 auxiliary-geometry layout on fit clusters only."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prism.v3 import t16_dual_critics as kernel
from prism.v3 import task_admission as ta
from scripts import v3_mdcath_t16_dual_critics as critics
from scripts import v3_mdcath_t16_expansion as expansion

io = critics.io
OUT = Path("results/v3/task_admission_v1/t16_geometry_oof.json")
FOLDS = 8


def main():
    cfg, _, _ = critics.registered()
    contract = ta.Contract()
    doc = io.READZ(expansion.TRAIN)
    fit = [r for r in io.READZ(critics.PREFIX)["rows"] if r["track"] == "fit"]
    labels = {critics.identity(r): r for r in critics.old.compiled_labels(critics.cfg_for_labels(cfg), doc["rows"])
              if r["horizon"] == cfg["horizon"] and r["eligible"]}
    clusters = np.array([r["cluster"] for r in fit])
    names = np.unique(clusters)
    fold_of = dict(zip(names, np.random.default_rng(contract.seed).permutation(len(names)) % FOLDS))
    fold = np.array([fold_of[c] for c in clusters])
    start = perf_counter()
    loss = {arm: np.full(len(fit), np.nan) for arm in critics.REP_ARMS}
    for k in range(FOLDS):
        train = [r for r, f in zip(fit, fold) if f != k]
        held_idx = np.flatnonzero(fold == k)
        held = [fit[i] for i in held_idx]
        design = critics.prediction_design(train)
        models = {}
        for arm in critics.REP_ARMS:
            x, y = critics.hazard_training(train, design[arm], labels, cfg["lead_count"])
            models[arm] = make_pipeline(StandardScaler(), LogisticRegression(C=.025, max_iter=300)).fit(x, y)
        cdfs = critics.representation(models, held, cfg["lead_count"])
        for arm, cdf in cdfs.items():
            for i, row, z in zip(held_idx, held, cdf, strict=True):
                lab = labels[critics.identity(row)]
                if lab["identifiable_through"]:
                    loss[arm][i] = kernel.onset_loss(z, lab["event_lead"], lab["identifiable_through"])
    scored = np.isfinite(loss["history"])
    event = np.array([bool(labels[critics.identity(r)]["event_lead"]) for r in fit])
    cov = dict(clusters=len(set(clusters[scored])), event_clusters=len(set(clusters[scored & event])))
    gain = ta.gate_gain(loss["history"][scored], loss["geometry"][scored], clusters[scored], contract)
    region = ta.gate_region(loss["swap"][scored], loss["geometry"][scored], clusters[scored], contract)
    # margins are in Brier units for this family, as registered in the dual-critic config (0.01)
    gates = dict(contract=contract, budget=None, gap=None, gain=gain, region=region, retention=None)
    status = ta.decide(cov, gates)
    OUT.write_text(json.dumps(dict(
        task="T16 auxiliary-geometry layout vs target history, leave-cluster-out on fit clusters",
        commit=io.support.git("rev-parse", "HEAD"), contract_digest=contract.digest(), folds=FOLDS, windows=int(scored.sum()),
        coverage=cov, mean_loss={a: float(np.nanmean(v)) for a, v in loss.items()}, gain=gain, region=region,
        not_run=["budget", "gap", "retention"], status=list(status), wall_s=perf_counter() - start,
        caveat="The dev-track result for this layout (geometry minus history about 0) was seen before this pass, "
               "so this is not outcome-blind. T16 observables are directly executable, so the budget gate is undefined."),
        indent=2) + "\n")
    print(status, cov, gain, region)


if __name__ == "__main__":
    main()
