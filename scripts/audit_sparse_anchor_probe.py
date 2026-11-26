"""Measure direct endpoint prediction from the learned sparse history alone."""

import argparse
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts import run_atom_alignment as ex
from scripts.audit_mixture_bottleneck import features, fit, predict, score
from scripts.audit_sparse_anchor_forecaster import from_saved, project_development
from scripts.evaluate_regime_secondary import REGISTRY, read_development
from scripts.refine_atom_alignment import static_metadata
from scripts.summarize_regime_rollout import read
from scripts.train_sparse_anchor_capacity import ARMS, MIXTURE_SOURCE, RESULT, RUN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=tuple(ARMS), required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    started = time.monotonic()
    protocol = json.loads((RUN/"protocol.json").read_text())
    parent = MIXTURE_SOURCE/"protocol.json"
    if protocol["parent_sha256"] != ex.sha(parent) or protocol["secondary_sha256"] != ex.sha(REGISTRY):
        raise ValueError("Changed training indexes or development registry")
    indexes = json.loads(parent.read_text())["training_indexes"]
    available = ex.cases(ex.read("train",ex.CFG["train_replicas"]),True)
    train = [available[i] for i in indexes]
    del available
    group = json.loads(REGISTRY.read_text())
    dev = ex.cases(read_development(group))
    static_metadata(train)
    static_metadata(dev)
    seeds = protocol["seeds"]
    y_train = np.asarray([r[3] for r in train])
    t_train = np.asarray([r[1].task for r in train])
    y_dev = np.asarray([r[3] for r in dev])
    t_dev = np.asarray([r[1].task for r in dev])
    predictions, metrics = {}, {}
    for seed in seeds:
        step = time.monotonic()
        predictor, _ = from_saved(args.arm, seed, args.device)
        x_train, x_dev = [features(project_development(predictor, examples, args.device, 48)[0])
                          for examples in (train, dev)]
        model = {task:fit(x_train[t_train==task], y_train[t_train==task], task) for task in range(10)}
        predicted = np.empty(len(dev))
        for task, expert in model.items():
            mask = t_dev == task
            predicted[mask] = ex.score(predict(expert, x_dev[mask], task), y_dev[mask], t_dev[mask])
        predictions[seed] = predicted
        metrics[seed] = {"seconds":time.monotonic()-step, "features":x_dev.shape[1]}
        print(seed, "completed", round(metrics[seed]["seconds"],1), flush=True)
    raw_lock = Path("results/regime_rollout/secondary_development/matched_scores.jsonl.gz")
    comparison, rows = score(dev, predictions, read(raw_lock), "comparator", group["validation"])
    raw = RESULT/f"direct_probe_{args.arm}.jsonl.gz"
    with gzip.open(raw,"wt") as stream:
        for item in rows:
            stream.write(json.dumps(item,allow_nan=False)+"\n")
    ex.save(RESULT/f"direct_probe_{args.arm}.json",dict(scope="48-domain endpoint diagnostic",
        training=len(train),dev=len(dev),history_ns=2,horizon_ns=16,arm=args.arm,seeds=seeds,
        fit=metrics,raw_sha256=ex.sha(raw),against_specialists=comparison,seconds=time.monotonic()-started))


if __name__=="__main__":
    main()
