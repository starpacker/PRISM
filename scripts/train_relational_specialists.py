"""Develop independent same-window mdCATH geometry and event specialists."""

from collections import defaultdict
from functools import lru_cache
import gzip
import json
from pathlib import Path
import subprocess
import time

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from scripts import run_atom_alignment as ex
from scripts.refine_atom_alignment import STATIC, static_metadata


STORE = Path("artifacts/relational_specialists")
RESULT = Path("results/relational_rollout")
SEED = 26112669
MAX_WINDOWS = 12000
FIT = {"max_iter": 135, "max_leaf_nodes": 19, "l2_regularization": 2.,
       "early_stopping": False, "random_state": SEED}


@lru_cache(maxsize=200)
def alpha_atoms(atom_labels):
    return np.array([i for i, name in enumerate(atom_labels) if name.endswith(":CA")])


def lengths(x, a, b):
    return np.linalg.norm(x[:, a] - x[:, b], axis=-1)


def groups(reference, idx):
    """Generic within-region reference near-neighbor residue pairs."""
    if not len(idx):
        return np.array([],dtype=int),np.array([],dtype=int)
    a,b=np.triu_indices(len(idx),k=4)
    a,b=idx[a],idx[b]
    good=np.linalg.norm(reference[a]-reference[b],axis=-1)<.8
    return a[good],b[good]


def region_features(x, reference, idx):
    if not len(idx):
        return np.zeros((3,8))
    area=x[:,idx]
    center=area.mean(1)
    radius=((area-center[:,None])**2).sum(-1).mean(-1)**.5
    reference_center=reference[idx].mean(0)
    baseline_radius=((reference[idx]-reference_center)**2).sum(-1).mean()**.5
    a,b=groups(reference,idx)
    native=lengths(x,a,b)
    local=lengths(x,idx[:-3],idx[3:])
    # CA distances at short sequence separation describe local conformation.
    return np.column_stack((
        radius, radius - baseline_radius,
        native.mean(1) if len(a) else np.zeros(3),
        (native < .8).mean(1) if len(a) else np.zeros(3),
        local.mean(1) if len(idx) >= 4 else np.zeros(3),
        local.std(1) if len(idx) >= 4 else np.zeros(3),
        (local < .62).mean(1) if len(idx) >= 4 else np.zeros(3),
        (local > .80).mean(1) if len(idx) >= 4 else np.zeros(3),
    ))


def features(row):
    tr,q,t,_=row
    idx=alpha_atoms(tr.atom_labels)
    x=tr.xyz[t-2:t+1,idx]
    reference=STATIC[tr.protein][0][idx]
    role=q.mask[idx]
    a=np.flatnonzero(role==1)
    b=np.flatnonzero(role==2)
    if q.task in (4,5):
        dist=lengths(x,a,b)[:,0]
        return np.r_[tr.temp,t,dist,np.diff(dist),np.linalg.norm(reference[a]-reference[b])]
    universe=np.arange(len(idx))
    global_path=region_features(x,reference,universe)
    if q.task==2:
        blocks=np.array_split(universe,12)
        positions=np.stack([x[:,k].mean(1) for k in blocks],axis=1)
        spacing=np.linalg.norm(np.diff(positions,axis=1),axis=-1).mean(1)
        global_path=np.column_stack((global_path,spacing))
    local_a=region_features(x,reference,a)
    local_b=region_features(x,reference,b)
    if len(a) and len(b):
        left,right=np.repeat(a,len(b)),np.tile(b,len(a))
        cross=lengths(x,left,right)
        native=np.linalg.norm(reference[left]-reference[right],axis=-1)<.8
        cross_path=np.column_stack((cross.min(1),cross.mean(1),(cross<.8).mean(1),
                                    (cross[:,native]<.8).mean(1) if native.any() else np.zeros(3)))
    else:
        cross_path=np.zeros((3,4))
    combined=np.column_stack((global_path,local_a,local_b,cross_path))
    # Use static-reference declarations plus licensed measured history. No MD frame 0
    # coordinate is needed at origins later than 2 ns.
    specific=(q.task in (7,8,9))
    if specific:
        dssp = q.components if q.task==8 else q.y[:,None]
        combined=np.column_stack((combined,dssp[t-2:t+1]))
    return np.r_[tr.temp,t,len(idx),len(a),len(b),combined.ravel(),np.diff(combined,axis=0).ravel()]


def fit_and_score(rows, dev):
    rng=np.random.default_rng(SEED)
    out={}
    params={}
    STORE.mkdir(parents=True,exist_ok=True)
    RESULT.mkdir(parents=True,exist_ok=True)
    models={}
    raw=RESULT/"specialist_scores.jsonl.gz"
    with gzip.open(raw,"wt") as blob:
        for task,index in enumerate(ex.training_set_index(rows)):
            start=time.monotonic()
            choose=rng.choice(index,min(MAX_WINDOWS,len(index)),replace=False)
            fit=[rows[i] for i in choose]
            x=np.stack([features(r) for r in fit])
            y=np.asarray([r[3] for r in fit])
            if task in ex.CONT:
                estimators=[HistGradientBoostingRegressor(loss="quantile",quantile=q,**FIT).fit(x,y)
                            for q in (np.arange(12)+.5)/12]
            else:
                estimators=[HistGradientBoostingClassifier(**FIT).fit(x,y)]
            models[task]=estimators
            cost=time.monotonic()-start
            eval_rows=[r for r in dev if r[1].task==task]
            truth=np.asarray([r[3] for r in eval_rows])
            dev_x=np.stack([features(r) for r in eval_rows])
            if task in ex.CONT:
                estimate=np.stack([f.predict(dev_x) for f in estimators],axis=1)
            else:
                estimate=estimators[0].predict_proba(dev_x)[:,1,None]
            scores=ex.score(estimate,truth,np.full(len(truth),task))
            grouped=defaultdict(list)
            for r,s,m in zip(eval_rows,scores,estimate,strict=True):
                tr,q,t,y=r
                grouped[tr.protein].append(float(s))
                blob.write(json.dumps(dict(protein=tr.protein,query=q.key,t=t,temp=tr.temp,
                    replica=tr.replica,task=task,target=y,score=float(s),predictions=m.tolist()))+"\n")
            out[task]=float(np.mean([np.mean(g) for g in grouped.values()]))
            params[task]=dict(train=len(fit),validation=len(eval_rows),fit_seconds=cost)
            print(task,out[task],params[task],flush=True)
    checkpoint=STORE/"specialists.joblib"
    joblib.dump(models,checkpoint,compress=3)
    return out,params,ex.sha(raw),ex.sha(checkpoint)


def main():
    begin=time.monotonic()
    train=ex.cases(ex.read("train",ex.CFG["train_replicas"]),True)
    dev=ex.cases(ex.read("validation",[ex.CFG["validation_replica"]]))
    static_metadata(train)
    static_metadata(dev)
    scores,counts,raw,checkpoint=fit_and_score(train,dev)
    ex.save(RESULT/"specialists.json",dict(scores=scores,cost=counts,fit=FIT,
            config_sha256=ex.sha(Path(__file__)),data_split_sha256=ex.sha(ex.MANIFEST),
            raw_sha256=raw,checkpoint_sha256=checkpoint,seconds=time.monotonic()-begin,
            history_ns=2,lead_ns=16,eval_protocol="existing development only",
            code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))


if __name__=="__main__":
    main()
