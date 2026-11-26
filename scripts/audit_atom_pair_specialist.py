"""Post-hoc two-C-alpha control on the frozen distance/contact queries."""

from collections import defaultdict
from functools import lru_cache
import csv
import gzip
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from scripts import run_atom_alignment as e

@lru_cache(None)
def ca_index(labels,residues):
    return dict(zip((residues[i] for i,name in enumerate(labels) if name.endswith(":CA")),
                    (i for i,name in enumerate(labels) if name.endswith(":CA")),strict=True))

def features(rows):
    x=np.empty((len(rows),7))
    for n,(tr,q,t,y) in enumerate(rows):
        a,b=map(int,q.key.split("/")[-1].split("-"))
        ca=ca_index(tr.atom_labels,tuple(tr.resid))
        ia,ib=ca[a],ca[b]
        assert q.mask[ia]==1 and q.mask[ib]==2
        dx=np.linalg.norm(tr.xyz[t-2:t+1,ia]-tr.xyz[t-2:t+1,ib],axis=-1)
        x[n]=[*dx,*np.diff(dx),tr.temp,t]
    return x

def case_keys(data):
    return [(t.protein,t.replica,t.temp,k,q.task,q.key) for t,q,k,y in data]

def paired(result,rows,baseline):
    dic=defaultdict(list)
    for (tr,*_),a,b in zip(rows,result,baseline,strict=True):
        dic[tr.protein].append((a,b))
    means=np.array([np.mean(v,axis=0) for v in dic.values()])
    gains=means[:,0]-means[:,1]
    rng=np.random.default_rng(20261126)
    vals=rng.choice(gains,size=(10000,len(gains))).mean(1)
    return {"specialist":means[:,0].mean(),"baseline":means[:,1].mean(),
            "gain_specialist_minus_baseline":gains.mean(),"ci95":np.quantile(vals,[.025,.975]).tolist()}

def main():
    start = time.monotonic()
    opts=dict(max_iter=90,max_leaf_nodes=15,l2_regularization=2.,random_state=97,early_stopping=False)
    obs=e.cases(e.read('train',e.CFG['train_replicas']),True)
    nets={}
    for task in (4,5):
        train=[z for z in obs if z[1].task==task]
        X=features(train); y=np.array([z[3] for z in train])
        if task==4:
            nets[4]=[HistGradientBoostingRegressor(loss="quantile",quantile=q,**opts).fit(X,y)
                     for q in (np.arange(8)+.5)/8]
        else:
            nets[5]=HistGradientBoostingClassifier(**opts).fit(X,y)
        print("fit",task,len(train),flush=True)
    fit_seconds = time.monotonic() - start
    score_start = time.monotonic()
    predictions = []
    ref=defaultdict(list)
    with gzip.open(e.RESULT/'scores.csv.gz','rt') as f:
        for a in csv.DictReader(f):
            if a['fold']=='unseen_protein' and int(a['task']) in (4,5) and a['method'] in ('aligned','observable'):
                key=(a['protein'],int(a['replica']),int(a['temp']),int(a['time']),int(a['task']),a['query'])
                ref[key,a['method']].append(float(a['score']))
    reports={}
    for name,source,rep in (("validation","validation",3),("unseen_protein","unseen_protein",4)):
        test=e.cases(e.read(source,[rep]))
        for task in (4,5):
            rows=[z for z in test if z[1].task==task]
            X=features(rows);y=np.array([z[3] for z in rows])
            fit=nets[task]
            p=np.column_stack([sub.predict(X) for sub in fit]) if task==4 else fit.predict_proba(X)[:,1,None]
            scores=e.score(p,y,np.full(len(rows),task))
            for k, target, estimate, score in zip(case_keys(rows), y, p.tolist(), scores, strict=True):
                predictions.append(dict(zip(("protein", "replica", "temperature", "time", "task", "query"),
                                            k, strict=True), fold=name, target=float(target),
                                        forecast=estimate, score=float(score)))
            if name=="unseen_protein":
                reports[f"{name}.{task}"]={m:paired(scores,rows,[np.mean(ref[k,m]) for k in case_keys(rows)])
                                       for m in ('aligned','observable')}
            else:
                reports[f"{name}.{task}"]={"case_mean":scores.mean()}
    raw_path = e.RESULT / "pair_specialist_scores.jsonl.gz"
    with gzip.open(raw_path, "wt") as stream:
        for row in predictions:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    e.save(e.RESULT / "pair_specialist.json", {
        "code_base": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "script_sha256": e.sha(Path(__file__)),
        "split_sha256": e.sha(e.MANIFEST),
        "frozen_scores_sha256": e.sha(e.RESULT / "scores.csv.gz"),
        "raw_sha256": e.sha(raw_path),
        "fit_seconds_including_io": fit_seconds,
        "score_seconds_including_io": time.monotonic() - score_start,
        "estimand": "Post-hoc, pointwise paired 95% bootstrap by protein on a split with one protein per sequence cluster.",
        "fit_examples_each_task": [36288, 36288],
        "model_options": opts,
        "comparisons": reports})
    print(json.dumps(reports, indent=2))
if __name__=="__main__":
    main()
