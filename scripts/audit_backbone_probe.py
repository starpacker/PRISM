"""Test how much licensed backbone evidence is lost at hard atom selection."""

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
from scripts.audit_backbone_support import TASKS, topology
from scripts.audit_coherent_regime import restore
from scripts.audit_mixture_bottleneck import fit, predict
from scripts.evaluate_regime_secondary import REGISTRY, read_development
from scripts.refine_atom_alignment import STATIC, extras, static_metadata
from scripts.summarize_regime_rollout import key, read
from scripts.train_coherent_regime import MIXTURE_SOURCE, RESULT, RUN


def dihedral(x,ids):
    p=x[:,ids]
    u,v,w=np.diff(p,axis=2).transpose(2,0,1,3)
    a=np.cross(u,v)
    b=np.cross(v,w)
    norm=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    unit=v/np.linalg.norm(v,axis=-1,keepdims=True).clip(min=1e-8)
    sine=(np.cross(a,b)*unit).sum(-1)/norm.clip(min=1e-8)
    cosine=(a*b).sum(-1)/norm.clip(min=1e-8)
    return sine,cosine


def extract(trace,query,origin,picked,top,*,history=True):
    slots,known,adjacent,ox,nitrogen=top
    n=len(slots)
    present=np.ones(len(trace.elem),dtype=bool)
    if picked is not None:
        present.fill(False)
        present[picked]=True
    local=(trace.xyz[origin-2:origin+1] if history else
           np.broadcast_to(trace.xyz[origin:origin+1], (3,*trace.xyz.shape[1:])))
    static=STATIC[trace.protein][0][None]
    resid_phi=np.flatnonzero(adjacent&known[1:,:3].all(1))+1
    resid_psi=np.flatnonzero(adjacent&known[:-1,:3].all(1))
    phi=np.column_stack((slots[resid_phi-1,2],slots[resid_phi,:3]))
    psi=np.column_stack((slots[resid_psi,:3],slots[resid_psi+1,0]))
    acceptor=slots[ox,3]
    donor=slots[nitrogen,0]
    role=np.where(known[:,1],query.mask[slots[:,1]],0)
    values=[]
    for which in (1,2):
        if query.task==3:
            region=known[:,1] if which==1 else np.zeros(n,dtype=bool)
        else:
            region=role==which
        for centers,ids in ((resid_phi,phi),(resid_psi,psi)):
            eligible=region[centers]
            keep=eligible&present[ids].all(1)
            chosen=ids[keep]
            if len(chosen):
                sin,cos=dihedral(local,chosen)
                ref_sin,ref_cos=dihedral(static,chosen)
                change=1.-(sin*ref_sin+cos*ref_cos)
                data=np.column_stack((sin.mean(1),cos.mean(1),change.mean(1),change.std(1)))
            else:
                data=np.full((3,4),np.nan)
            values.extend((keep.sum()/max(1,eligible.sum()),*data.ravel(),*np.diff(data,axis=0).ravel()))
        eligible=region[ox]
        keep=eligible & present[acceptor] & present[donor]
        if keep.any():
            lengths=np.linalg.norm(local[:,acceptor[keep]]-local[:,donor[keep]],axis=-1)
            distances=np.column_stack((lengths.mean(1),(lengths<.36).mean(1),lengths.std(1)))
        else:
            distances=np.full((3,3),np.nan)
        values.extend((keep.sum()/max(1,eligible.sum()),*distances.ravel(),*np.diff(distances,axis=0).ravel()))
    return np.r_[trace.temp,origin,np.asarray(values)]


@torch.inference_mode()
def collect(selector,capacity,rows):
    top={}
    values=defaultdict(list)
    for start in range(0,len(rows),48):
        part=rows[start:start+48]
        xyz,elem,resid,role,task,_=ex.batch(part,"cuda:0")
        meta=extras(part,"cuda:0")
        chosen=select_support(selector,xyz,elem,resid,canonical_roles(role,task),task,
                              meta["reference"],meta["names"],capacity).cpu().numpy()
        for (tr,q,t,_),ids in zip(part,chosen,strict=True):
            if tr.protein not in top:
                top[tr.protein]=topology(tr)
            values["selected"].append(extract(tr,q,t,np.unique(ids[ids>=0]),top[tr.protein]))
            values["full_legal"].append(extract(tr,q,t,None,top[tr.protein]))
    return {k:np.stack(v) for k,v in values.items()}


def main():
    torch.set_num_threads(1)
    start=time.monotonic()
    p=json.loads((RUN/"protocol.json").read_text())
    base=MIXTURE_SOURCE/"protocol.json"
    if p["secondary_sha256"]!=ex.sha(REGISTRY) or p["train_protocol_sha256"]!=ex.sha(base):
        raise ValueError("Changed data for backbone probe")
    train_all=ex.cases(ex.read("train",ex.CFG["train_replicas"]),True)
    train=[train_all[i] for i in json.loads(base.read_text())["training_indexes"] if train_all[i][1].task in TASKS]
    del train_all
    registry=json.loads(REGISTRY.read_text())
    dev=[r for r in ex.cases(read_development(registry)) if r[1].task in TASKS]
    static_metadata(train)
    static_metadata(dev)
    qt,qd=[np.asarray([x[1].task for x in data]) for data in (train,dev)]
    yt,yd=[np.asarray([x[3] for x in data]) for data in (train,dev)]
    lock=read(Path("results/regime_rollout/secondary_development/matched_scores.jsonl.gz"))
    cluster={v["system"]:v["cluster"] for v in registry["validation"]}
    info=defaultdict(lambda:defaultdict(lambda:defaultdict(lambda:defaultdict(list))))
    path=RESULT/"backbone_probe.jsonl.gz"
    with gzip.open(path,"wt") as out:
        for seed in p["cfg"]["seeds"]:
            model,_=restore("source",seed,"cuda:0")
            x,v=(collect(model.selector,model.capacity,rows) for rows in (train,dev))
            for arm,w in x.items():
                for q in TASKS:
                    tr=qt==q
                    dv=qd==q
                    # A task may have no observed motif for some columns.
                    observed=np.isfinite(w[tr]).any(axis=0)
                    fitted=fit(w[tr][:,observed],yt[tr],q)
                    score=ex.score(predict(fitted,v[arm][dv][:,observed],q),yd[dv],qd[dv])
                    ordered=[r for r,j in zip(dev,dv,strict=True) if j]
                    for (trace,task,origin,target),value in zip(ordered,score,strict=True):
                        row=dict(seed=seed,arm=arm,protein=trace.protein,temp=trace.temp,replica=trace.replica,
                            origin=origin,task=q,query=task.key,target=target,score=float(value))
                        truth=lock[key(row)]
                        if abs(truth["target"]-target)>1e-12:
                            raise ValueError("Locked targets changed")
                        row["specialist"]=truth["comparator"]
                        group=cluster[trace.protein]
                        info[q][arm][group][trace.protein].append((value,truth["comparator"]))
                        out.write(json.dumps(row,allow_nan=False)+"\n")
            print(seed,"backbone readout",round(time.monotonic()-start,1),flush=True)
    results={}
    for q,arms in info.items():
        labels=sorted(arms["selected"])
        scores={a:np.asarray([np.mean([np.mean(v,axis=0) for v in groups[k].values()],axis=0)
                              for k in labels]) for a,groups in arms.items()}
        deltas=scores["selected"][:,0]-scores["full_legal"][:,0]
        results[q]=dict(selected=float(scores["selected"][:,0].mean()),
            full_legal=float(scores["full_legal"][:,0].mean()),specialist=float(scores["selected"][:,1].mean()),
            paired_ci95=bootstrap_ci(deltas,26118490+q))
    ex.save(RESULT/"backbone_probe.json",dict(scope="48-domain direct diagnostic",rows=len(dev),
        train_rows=len(train),sha256=ex.sha(path),scores=results,seconds=time.monotonic()-start))


if __name__=="__main__":
    main()
