"""Independently aggregate native neural seed rows and reproduce the registered paired intervals."""
from argparse import ArgumentParser
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from scripts.v2_benchmark_task_coverage import _write


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix==".gz" else p.read_bytes())


def verify(path):
    cfg,summary=read(path/"config.json"),read(path/"summary.json")
    records=read(path/"targets.json.gz")["rows"]
    ids=("system","cluster","replica","track","query","origin")
    keys=[tuple(r[k] for k in ids) for r in records]
    if len(keys)!=len(set(keys)) or len(keys)!=5847:
        raise ValueError("incomplete independently enumerated identities")
    per_window=defaultdict(dict)
    used={}
    for logfile,wanted in summary["settings"].items():
        p=Path(logfile)
        got=sha256(p.read_bytes()).hexdigest()
        if got!=wanted:
            raise ValueError("seed manifest changed")
        used[str(p)]=got
        spec=read(p)
        seed=spec["seed"]
        raw=path/f"neural_{seed}.raw.json.gz"
        if sha256(raw.read_bytes()).hexdigest()!=spec["raw_sha256"]:
            raise ValueError("seed score archive changed")
        for row in read(raw)["rows"]:
            key=tuple(row["identity"])
            if seed in per_window[key]:
                raise ValueError("duplicate seed observation")
            per_window[key][seed]=row["seeded"]
    if set(keys)!=set(per_window) or any(len(v)!=3 for v in per_window.values()):
        raise ValueError("missing common-model window")
    # Map every window to its metric, fitted-model seed and cluster; use full
    # acquisition identities rather than the order in either scored artifact.
    units=defaultdict(lambda:defaultdict(lambda:defaultdict(lambda:defaultdict(list))))
    for key,reference in zip(keys,records,strict=True):
        outcomes=dict(reference["scores"])
        r=per_window[key]
        for arm in cfg["arms"]:
            draws=[]
            for seed,by_arm in sorted(r.items()):
                if arm not in by_arm:
                    if arm!="frozen_linear":
                        raise ValueError("lost an arm or training seed")
                    continue
                sample_scores=by_arm[arm]
                if len(sample_scores)!=3:
                    raise ValueError("incomplete sampling budget")
                score=sum(sample_scores)/3
                draws.append(score)
                if arm!="frozen_linear":
                    outcomes[f"{arm}_{seed}"]=score
            if len(draws)!=(1 if arm=="frozen_linear" else 3):
                raise ValueError("incorrect estimator averaging")
            outcomes[arm]=sum(draws)/len(draws)
        for method,value in outcomes.items():
            units[reference["track"],reference["family"]][method][reference["cluster"]][reference["system"]].append(value)
    max_value=max_interval=0.
    means=intervals=0
    for (role,f),methods in units.items():
        expected=summary["roles"][role][f]
        clusters=sorted(methods["four_multi"])
        if clusters!=expected["cluster_names"] or set(methods)!=set(expected["macro"]):
            raise ValueError("different cluster set or estimators")
        vectors={}
        for arm,metrics in methods.items():
            v=[sum(sum(x)/len(x) for x in metrics[c].values())/len(metrics[c]) for c in clusters]
            vectors[arm]=np.asarray(v)
            max_value=max(max_value,abs(sum(v)/len(v)-expected["macro"][arm]))
            means+=1
        rng=np.random.default_rng(cfg["bootstrap_seed"])
        draws=rng.choice(len(clusters),(5000,len(clusters)),replace=True)
        for pair,registered in expected["paired"].items():
            left,right=pair.split("-",maxsplit=1)
            delta=vectors[left]-vectors[right]
            interval=np.percentile(delta[draws].mean(axis=1),[2.5,97.5])
            max_interval=max(max_interval,float(np.max(np.abs(interval-registered["ci95"]))),abs(float(np.mean(delta))-registered["mean"]))
            intervals+=1
    if max_value>1e-12 or max_interval>1e-12:
        raise ValueError("independent macro or paired confidence interval differs")
    return dict(tracks_families=len(units),windows=len(keys),seed_rows=len(keys)*3,macro_means=means,
                paired_intervals=intervals,max_mean_delta=max_value,max_interval_or_contrast_delta=max_interval,
                source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),parents=used,
                summary_sha256=sha256((path/"summary.json").read_bytes()).hexdigest())


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("results/benchmark/atlas_neural_memory_eval_v1"))
    path=parser.parse_args().out
    d=verify(path)
    _write(path/"score_audit.json",d)
    print(d["macro_means"],d["paired_intervals"],d["max_mean_delta"],d["max_interval_or_contrast_delta"])
