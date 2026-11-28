"""Sensitivity check with bounded layout gains and untouched physical diagnostics."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from prism.v2.context_projector import GainRanker
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_train_layout_proposer as plan
from scripts import v2_train_region_proposer as base
from scripts.v2_train_open_relational_projector import writez

DEST = plan.DEST / "bounded_utility"


def bounded_gain(single, pair):
    a, b = np.broadcast_arrays(np.asarray(single, dtype=float), np.asarray(pair, dtype=float))
    if not (np.isfinite(a).all() and np.isfinite(b).all()) or np.any(a < 0) or np.any(b < 0):
        raise ValueError("paired layout risks must be finite and nonnegative")
    scale = np.maximum(a, b)
    x = np.divide(a, scale, where=scale>0, out=np.zeros_like(scale))
    y = np.divide(b, scale, where=scale>0, out=np.zeros_like(scale))
    return np.divide(x-y, x+y, where=scale>0, out=np.zeros_like(scale))


def freeze():
    cohort, _, cfg = plan.registered()
    sources = [plan.DEST/"config.json", plan.DEST/"fit.json", Path(__file__),
               *(plan.archive_path(case) for case in cohort["train"])]
    coverage._write(DEST/"config.json", dict(
        commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        parent_sha256=cfg["sha256"], sources={str(p):base.file_hash(p) for p in sources},
        rule="Fit normalized change (singleton risk - pair risk)/(singleton risk + pair risk), "
             "convention zero at two zero risks. Use the same features, original tasks and three physical slots. "
             "Calibrate STOP with bounded relative risk on R1. Development retains original unbounded diagnostic.",
        cuts=cfg["cuts"], scope="Training-only sensitivity motivated by extreme R1 normalization. "
             "Reuse prior development tracks; final test stays sealed."))


def configuration():
    cohort, _, layout = plan.registered()
    path = DEST/"config.json"
    cfg = base.read(path)
    if cfg["parent_sha256"] != layout["sha256"] or any(
            base.file_hash(Path(p)) != h for p,h in cfg["sources"].items()):
        raise ValueError("frozen bounded-utility training inputs changed")
    return cohort, layout, base.file_hash(path)


def model_for(rows):
    rows = [r for r in rows if len(r[1])]
    counts = Counter((t["family"], t["cluster"]) for t, x, y in rows)
    cluster_count = Counter(f for f,c in counts)
    weights = np.concatenate([np.full(len(x), 1/(len(x)*cluster_count[t["family"]]*counts[t["family"],t["cluster"]]))
                              for t, x, y in rows])
    features = np.concatenate([x for t, x, y in rows])
    utility = np.concatenate([bounded_gain(t["single_score"][-1], y[:,-1]) for t,x,y in rows])
    return GainRanker.fit(features, utility, weights, ridge=.02)


def fit():
    cohort, cfg, own_hash = configuration()
    rows = plan.model_data(cohort["train"],cfg)
    start = perf_counter()
    results = defaultdict(list)
    for fold in range(5):
        model = model_for([r for r in rows if cfg["folds"][r[0]["cluster"]] != fold])
        held = [r for r in rows if cfg["folds"][r[0]["cluster"]] == fold]
        for cutoff in cfg["cuts"]:
            for row in plan.apply(held,model,cutoff):
                if row["n_pairs"]:
                    a, b = (row["scores"][arm][-1] for arm in ("single", "progressive"))
                    gain = float(bounded_gain(a,b))
                    results[cutoff].append((row["family"],row["cluster"],gain,row["action"]!="STOP"))
    grid = []
    for cutoff, values in results.items():
        units, families = defaultdict(list), defaultdict(list)
        for f,c,g,chose in values:
            units[f,c].append(g)
        for (f,c), unit in units.items():
            families[f].append(np.mean(unit))
        score = np.mean([np.mean(group) for group in families.values()])
        grid.append(dict(cutoff=cutoff, macro_gain=float(score), additions=sum(v[-1] for v in values)))
    selected = max(grid,key=lambda v:(v["macro_gain"],v["cutoff"]))
    model = model_for(rows)
    coverage._write(DEST/"fit.json", dict(threshold=selected["cutoff"], ranker=plan.npdict(model),
        grid=grid, tasks=len(rows), candidates=sum(len(x) for _,x,_ in rows),
        probing=own_hash, seconds=perf_counter()-start))
    print(selected, flush=True)


def evaluate():
    cohort, cfg, own_hash = configuration()
    checkpoint = base.read(DEST/"fit.json")
    if checkpoint["probing"] != own_hash:
        raise ValueError("bounded-utility model differs from registration")
    model = GainRanker(*(np.asarray(checkpoint["ranker"][k]) for k in ("mean","scale","coef")),
                       float(checkpoint["ranker"]["intercept"]))
    data = plan.model_data(cohort["development"],cfg)
    rows = list(plan.apply(data,model,checkpoint["threshold"]))
    scores = DEST/"development.json.gz"
    if scores.exists():
        raise FileExistsError(scores)
    writez(scores,rows)
    results = {}
    for track,family in sorted({(r["track"],r["family"]) for r in rows}):
        selected = [r for r in rows if r["track"]==track and r["family"]==family]
        clusters = defaultdict(list)
        for r in selected:
            clusters[r["cluster"]].append(r)
        indices = np.random.default_rng(cfg["seed"]).integers(len(clusters),size=(5000,len(clusters)))
        comparisons = {}
        for name in ("progressive","forced_pair","retrospective_oracle"):
            delta = np.array([np.mean([np.asarray(r["scores"][name])-r["scores"]["single"] for r in rs],axis=0)
                              for rs in clusters.values()])
            comparisons[name] = dict(mean=delta.mean(axis=0).tolist(),
                ci95=np.quantile(delta[indices].mean(axis=1),[.025,.975],axis=0).T.tolist())
        results[track+"/"+family] = dict(tasks=len(selected),clusters=len(clusters),
            actions=dict(Counter(r["action"] for r in selected)), raw_difference_vs_single=comparisons)
    coverage._write(DEST/"summary.json",dict(rows=len(rows),threshold=checkpoint["threshold"],
        fields=plan.side.FIELDS, tracks=results, rows_sha256=base.file_hash(scores),
        fit_sha256=base.file_hash(DEST/"fit.json")))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","fit","evaluate"))
    {"freeze":freeze,"fit":fit,"evaluate":evaluate}[parser.parse_args().stage]()
