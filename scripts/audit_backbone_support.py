"""Measure which backbone geometry is observable after learned atom selection."""

from collections import defaultdict
import gzip
import json
import time

import numpy as np
import torch

from prism.relational_rollout import canonical_roles
from prism.sparse_anchors import select_support
from scripts import run_atom_alignment as ex
from scripts.audit_coherent_regime import restore
from scripts.evaluate_regime_secondary import REGISTRY, read_development
from scripts.refine_atom_alignment import STATIC, extras, static_metadata
from scripts.train_coherent_regime import RESULT, RUN


TASKS=(3,7,8,9)
TYPES=("N","CA","C","O")


def topology(trace):
    n=int(trace.resid.max())+1
    slots=np.full((n,len(TYPES)),-1,dtype=int)
    for i,label in enumerate(trace.atom_labels):
        name=label.rsplit(":",1)[-1]
        if name in TYPES:
            slots[trace.resid[i],TYPES.index(name)]=i
    ref=STATIC[trace.protein][0]
    valid=slots>=0
    neighboring=(np.linalg.norm(ref[slots[:-1,2]]-ref[slots[1:,0]],axis=-1)<.22
                 ) & valid[:-1,2] & valid[1:,0]
    o,nitrogen=slots[:,3],slots[:,0]
    distance=np.linalg.norm(ref[o[:,None]]-ref[nitrogen[None]],axis=-1)
    ix=np.arange(n)
    pair=(distance<.36)&(np.abs(ix[:,None]-ix[None,:])>=3)&valid[:,3,None]&valid[None,:,0]
    a,b=np.nonzero(pair)
    return slots,valid,neighboring,a,b


def metrics(trace,query,picked,top):
    slots,valid,neighbor,a,b=top
    chosen=np.isin(slots,picked)&valid
    center=valid.all(1)
    phi=np.r_[False,neighbor & valid[1:,:3].all(1)]
    psi=np.r_[neighbor & valid[:-1,:3].all(1),False]
    angles=phi&psi
    observed=np.r_[False,chosen[:-1,2]] & chosen[:,:3].all(1) & np.r_[chosen[1:,0],False]
    regions=[]
    for code in ((1,2) if query.task==8 else (1,)):
        use=(query.mask[slots[:,1]]==code)&valid[:,1]
        if query.task==3:
            use=valid[:,1]
        def share(flag,eligible):
            return float((flag[eligible]).mean()) if eligible.any() else None
        pair=use[a]
        regions.append(dict(residues=int(use.sum()),any_atom=share(chosen.any(1),use),
            alpha=share(chosen[:,1],use),complete_backbone=share(chosen.all(1),use&center),
            both_torsions=share(observed,use&angles),
            static_oxygen_nitrogen=share(chosen[a,3]&chosen[b,0],pair),
            static_near_pairs=int(pair.sum())))
    return regions


@torch.inference_mode()
def main():
    started=time.monotonic()
    torch.set_num_threads(1)
    proto=json.loads((RUN/"protocol.json").read_text())
    if ex.sha(REGISTRY)!=proto["secondary_sha256"]:
        raise ValueError("Changed development registry")
    dev=[r for r in ex.cases(read_development(json.loads(REGISTRY.read_text()))) if r[1].task in TASKS]
    static_metadata(dev)
    data={}
    total=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    path=RESULT/"backbone_coverage.jsonl.gz"
    with gzip.open(path,"wt") as out:
        for seed in proto["cfg"]["seeds"]:
            model,_=restore("source",seed,"cuda:0")
            for i in range(0,len(dev),48):
                part=dev[i:i+48]
                xyz,elem,resid,role,task,_=ex.batch(part,"cuda:0")
                meta=extras(part,"cuda:0")
                index=select_support(model.selector,xyz,elem,resid,canonical_roles(role,task),task,
                                     meta["reference"],meta["names"],model.capacity).cpu().numpy()
                for (tr,q,t,_),selected in zip(part,index,strict=True):
                    if tr.protein not in data:
                        data[tr.protein]=topology(tr)
                    selected=np.unique(selected[selected>=0])
                    measurement=metrics(tr,q,selected,data[tr.protein])
                    out.write(json.dumps(dict(seed=seed,task=q.task,protein=tr.protein,query=q.key,origin=t,
                               replica=tr.replica,temp=tr.temp,distinct_atoms=len(selected),
                               regions=measurement),allow_nan=False)+"\n")
                    for metric in measurement[0]:
                        vals=[r[metric] for r in measurement if r[metric] is not None]
                        if vals:
                            total[q.task][metric][tr.protein].append(min(vals))
            print(seed,"audited exact backbone atoms",flush=True)
    result={q:{m:float(np.mean([np.mean(v) for v in g.values()])) for m,g in values.items()}
            for q,values in total.items()}
    ex.save(RESULT/"backbone_coverage.json",dict(scope="48-domain frozen support diagnostic",
        rows=len(dev),sha256=ex.sha(path),scores=result,seconds=time.monotonic()-started))
    print(result,flush=True)


if __name__=="__main__":
    main()
