"""Intervene on the learned route while keeping protein, origin and budget fixed."""

from collections import defaultdict
import gzip
import json
import time

import numpy as np
import torch

from prism.contact_aware_support import ContactAwareSelector
from prism.relational_rollout import canonical_roles
from prism.sparse_anchors import select_support
from scripts import run_atom_alignment as ex
from scripts.audit_anchor_contact_coverage import carbon_alpha, edges
from scripts.audit_sparse_anchor_forecaster import from_saved
from scripts.evaluate_regime_secondary import REGISTRY, load_weights, read_development
from scripts.refine_atom_alignment import STATIC, extras, static_metadata
from scripts.train_contact_aware_support import RESULT, RUN


def restore_selector(base, seed, cfg, device):
    width = base.prompt(torch.tensor([0],device=device)).shape[-1]
    new = ContactAwareSelector(base,width,edge_width=cfg["edge_width"],reuse_penalty=cfg["reuse_penalty"]).to(device)
    new.load_state_dict(load_weights(RUN/f"selector_{seed}.pt",device))
    return new.eval()


def coverage_of(a,b,index):
    return float((np.isin(a,index)&np.isin(b,index)).mean()) if len(a) else None


def same_atoms(x,y):
    return float(len(set(x)&set(y))/max(1,len(set(x)|set(y))))


@torch.inference_mode()
def audit(seed, rows, cfg, device, raw):
    parent,_=from_saved(cfg["anchor_arm"],seed,device)
    new=restore_selector(parent.selector,seed,cfg,device)
    records=[]
    with gzip.open(raw,"wt") as out:
        for start in range(0,len(rows),48):
            part=rows[start:start+48]
            xyz,elem,resid,role,task,_=ex.batch(part,device)
            meta=extras(part,device)
            role=canonical_roles(role,task)
            swapped=role.clone()
            changed=[]
            for i,(tr,q,_,_) in enumerate(part):
                alternate=next((p for p in tr.queries if p.task==q.task and p.key!=q.key),None)
                changed.append(alternate is not None)
                if alternate is not None:
                    swapped[i,:len(alternate.mask)]=torch.as_tensor(alternate.mask,device=device)
            support_args=(elem,resid,role,task,meta["reference"],meta["names"],parent.capacity)
            source=select_support(parent.selector,xyz,*support_args).cpu().numpy()
            factual=select_support(new,xyz,*support_args).cpu().numpy()
            single=select_support(new,xyz[:, -1:].expand_as(xyz),*support_args).cpu().numpy()
            counter=select_support(new,xyz,elem,resid,swapped,task,meta["reference"],
                                   meta["names"],parent.capacity).cpu().numpy()
            for (tr,q,t,_),m,a,b,c,sw in zip(part,source,factual,single,counter,changed,strict=True):
                m,a,b,c=[np.unique(v[v>=0]) for v in (m,a,b,c)]
                left,right=edges(STATIC[tr.protein][0],carbon_alpha(tr.atom_labels),q.mask,q.task==6)
                r=dict(protein=tr.protein,query=q.key,task=q.task,origin=t,temp=tr.temp,replica=tr.replica,
                    source_coverage=coverage_of(left,right,m),coverage=coverage_of(left,right,a),
                    collapse_history_coverage=coverage_of(left,right,b),
                    collapse_history_jaccard=same_atoms(a,b),
                    swap_coverage=coverage_of(left,right,c) if sw else None,
                    swap_jaccard=same_atoms(a,c) if sw else None)
                out.write(json.dumps(r,allow_nan=False)+"\n")
                records.append(r)
    return records


def summarize(rows):
    by_task=defaultdict(lambda:defaultdict(list))
    fields=("source_coverage","coverage","collapse_history_coverage","collapse_history_jaccard",
            "swap_coverage","swap_jaccard")
    for r in rows:
        by_task[r["task"]][r["protein"]].append(r)
    result={}
    for task,groups in by_task.items():
        result[task]={}
        for field in fields:
            parts=[[r[field] for r in v if r[field] is not None] for v in groups.values()]
            reduced=[float(np.mean(p)) for p in parts if p]
            result[task][field]=dict(mean=float(np.mean(reduced)) if reduced else None,domains=len(reduced))
    return result


def main():
    started=time.monotonic()
    torch.set_num_threads(1)
    protocol=json.loads((RUN/"protocol.json").read_text())
    if protocol["secondary_sha256"]!=ex.sha(REGISTRY):
        raise ValueError("Changed development registry")
    cfg=protocol["cfg"]
    rows=[x for x in ex.cases(read_development(json.loads(REGISTRY.read_text()))) if x[1].task in (1,6)]
    static_metadata(rows)
    evidence={}
    for seed in cfg["seeds"]:
        path=RESULT/f"selector_audit_{seed}.jsonl.gz"
        data=audit(seed,rows,cfg,"cuda:0",path)
        evidence[seed]=dict(rows=len(data),sha256=ex.sha(path),diagnostics=summarize(data))
        print(seed,evidence[seed]["diagnostics"],flush=True)
    ex.save(RESULT/"selector_audit.json",dict(scope="48-domain development, route interventions only",
        secondary_sha256=ex.sha(REGISTRY),results=evidence,seconds=time.monotonic()-started))


if __name__=="__main__":
    main()
