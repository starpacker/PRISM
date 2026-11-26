"""Measure information available in the selected atoms before lossy projection."""

from collections import defaultdict
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch

from prism.relational_rollout import canonical_roles
from prism.sparse_anchors import select_support
from scripts import run_atom_alignment as ex
from scripts.analyze_atom_alignment import bootstrap_ci
from scripts.audit_anchor_contact_coverage import carbon_alpha, edges
from scripts.audit_contact_selector import restore_selector
from scripts.audit_mixture_bottleneck import fit, predict
from scripts.audit_sparse_anchor_forecaster import from_saved
from scripts.evaluate_regime_secondary import REGISTRY, read_development
from scripts.refine_atom_alignment import STATIC, extras, static_metadata
from scripts.summarize_regime_rollout import key, read
from scripts.train_contact_aware_support import MIXTURE_SOURCE, RESULT, RUN


def edge_features(row,index):
    tr,q,t,_=row
    ref=STATIC[tr.protein][0]
    a,b=edges(ref,carbon_alpha(tr.atom_labels),q.mask,q.task==6)
    selected=(np.isin(a,index) & np.isin(b,index))
    a,b=a[selected],b[selected]
    law=tr.xyz[t-2:t+1]
    if len(a):
        d=np.linalg.norm(law[:,a]-law[:,b],axis=-1)
        reference=np.linalg.norm(ref[a]-ref[b],axis=-1)
        f=np.column_stack((np.mean(d<.8,axis=1),d.mean(1),d.std(1),
            np.mean(d-reference,axis=1),np.mean(abs(d-reference),axis=1)))
    else:
        f=np.full((3,5),np.nan)
    return np.r_[tr.temp,t,len(a),len(selected),len(a)/max(1,len(selected)),f.ravel(),np.diff(f,axis=0).ravel()]


@torch.inference_mode()
def collect(rows,base,learned,capacity,device):
    values=defaultdict(list)
    for i in range(0,len(rows),48):
        part=rows[i:i+48]
        xyz,elem,resid,role,task,_=ex.batch(part,device)
        role=canonical_roles(role,task)
        meta=extras(part,device)
        for name,selector in (("source",base),("relations",learned)):
            ids=select_support(selector,xyz,elem,resid,role,task,meta["reference"],meta["names"],capacity)
            for row,index in zip(part,ids.cpu().numpy(),strict=True):
                values[name].append(edge_features(row,np.unique(index[index>=0])))
    return {k:np.stack(v) for k,v in values.items()}


def main():
    started=time.monotonic()
    torch.set_num_threads(1)
    device="cuda:0"
    protocol=json.loads((RUN/"protocol.json").read_text())
    cfg=protocol["cfg"]
    if protocol["secondary_sha256"]!=ex.sha(REGISTRY):
        raise ValueError("Changed development registry")
    train_source=ex.cases(ex.read("train",ex.CFG["train_replicas"]),True)
    indices=json.loads((MIXTURE_SOURCE/"protocol.json").read_text())["training_indexes"]
    train=[train_source[i] for i in indices if train_source[i][1].task in (1,6)]
    del train_source
    reg=json.loads(REGISTRY.read_text())
    dev=[r for r in ex.cases(read_development(reg)) if r[1].task in (1,6)]
    for r in (train,dev):
        static_metadata(r)
    y_train=np.asarray([r[3] for r in train])
    q_train=np.asarray([r[1].task for r in train])
    y_dev=np.asarray([r[3] for r in dev])
    q_dev=np.asarray([r[1].task for r in dev])
    a=Path("results/regime_rollout/secondary_development/matched_scores.jsonl.gz")
    baseline=read(a)
    raw=RESULT/"support_readout.jsonl.gz"
    collected=[]
    with gzip.open(raw,"wt") as out:
        for seed in cfg["seeds"]:
            parent,_=from_saved(cfg["anchor_arm"],seed,device)
            real=restore_selector(parent.selector,seed,cfg,device)
            train_x,dev_x=(collect(r,parent.selector,real,parent.capacity,device) for r in (train,dev))
            for name,x in train_x.items():
                for q in (1,6):
                    keep=q_train==q
                    model=fit(x[keep],y_train[keep],q)
                    test=q_dev==q
                    draw=predict(model,dev_x[name][test],q)
                    metrics=ex.score(draw,y_dev[test],q_dev[test])
                    for (tr,p,t,y),s in zip((r for r in dev if r[1].task==q),metrics,strict=True):
                        row=dict(protein=tr.protein,task=q,temp=tr.temp,origin=t,replica=tr.replica,
                                 query=p.key,target=y,seed=seed,arm=name,score=float(s))
                        ref=baseline[key(row)]
                        if abs(ref["target"]-y)>1e-12:
                            raise ValueError("Locked target has changed")
                        row["specialist"]=ref["comparator"]
                        collected.append(row)
                        out.write(json.dumps(row,allow_nan=False)+"\n")
            print("readout",seed,round(time.monotonic()-started,1),flush=True)
    clusters={p["system"]:p["cluster"] for p in reg["validation"]}
    result={}
    for q in (1,6):
        grouping=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
        for r in collected:
            if r["task"]==q:
                grouping[r["arm"]][clusters[r["protein"]]][r["protein"]].append([r["score"],r["specialist"]])
        scores={}
        for arm,groups in grouping.items():
            scores[arm]={k:np.mean([np.mean(v,axis=0) for v in per_protein.values()],axis=0)
                         for k,per_protein in groups.items()}
        ordered=sorted(scores["source"])
        delta=np.array([scores["source"][k][0]-scores["relations"][k][0] for k in ordered])
        result[q]=dict(source=float(np.mean([scores["source"][k][0] for k in ordered])),
            relations=float(np.mean([scores["relations"][k][0] for k in ordered])),
            specialist=float(np.mean([scores["source"][k][1] for k in ordered])),
            paired_ci95=bootstrap_ci(delta,26116992+q))
    ex.save(RESULT/"support_readout.json",dict(scope="48-domain direct-readout diagnostic",
        history_ns=2,horizon_ns=16,train_rows=len(train),development_rows=len(dev),
        seconds=time.monotonic()-started,raw_sha256=ex.sha(raw),results=result))


if __name__=="__main__":
    main()
