"""Measure query dependence of frozen autonomous hard atom selections."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from scripts import run_atom_alignment as ex
from scripts.refine_atom_alignment import extras, static_metadata
from scripts.train_regime_rollout import GeometryModel, RESULT, RUN, state_truth
from scripts.train_relational_rollout import STORE


@torch.inference_mode()
def swapped_queries(net, stats, rows, device):
    aggregates=defaultdict(lambda:defaultdict(list))
    for start in range(0,len(rows),20):
        chunk=rows[start:start+20]
        part=[]
        alternate=[]
        for tr,q,t,y in chunk:
            alternatives=[c for c in tr.queries if c.task==q.task and c.key!=q.key and not c.heldout]
            if alternatives:
                part.append((tr,q,t,y))
                alternate.append((tr,alternatives[0],t,y))
        if not part:
            continue
        raw=ex.batch(part,device)
        swap_role=ex.batch(alternate,device)[3]
        swap=(*raw[:3],swap_role,*raw[4:])
        current,ids=net.projection(*raw,**extras(part,device))
        replaced,other=net.projection(*swap,**extras(part,device))
        task=raw[4]
        target=state_truth(part,[0],device)[:,0]
        decoded=[net.read(z[:,-1],task)*stats[task,1]+stats[task,0] for z in (current,replaced)]
        errors=[(x-target).abs().mean(-1).tolist() for x in decoded]
        for n,(tr,q,_,_) in enumerate(part):
            a=set(ids[n].flatten().tolist())-{-1}
            b=set(other[n].flatten().tolist())-{-1}
            overlap=len(a & b)/max(len(a|b),1)
            aggregates[q.task][tr.protein].append([errors[0][n],errors[1][n],overlap])
    return {t:dict(proteins=len(p),windows=sum(map(len,p.values())),
                   values=np.mean([np.mean(values,axis=0) for values in p.values()],axis=0).tolist())
            for t,p in aggregates.items()}


def main():
    torch.set_num_threads(2)
    previous=json.loads((STORE/"protocol.json").read_text())
    protocol=json.loads((RUN/"protocol.json").read_text())
    if protocol["train_split"]!=ex.sha(ex.MANIFEST):
        raise ValueError("Development split differs from the training run")
    rows=ex.cases(ex.read("validation",[ex.CFG["validation_replica"]]))
    static_metadata(rows)
    device="cuda:0"
    results={}
    for seed in previous["config"]["seeds"]:
        for name,root in (("free",STORE),("utility",RUN)):
            path=root/f"geometry_{name}_{seed}.pt"
            expected=json.loads(path.with_suffix(".json").read_text())["sha256"]
            if ex.sha(path)!=expected:
                raise ValueError("Unexpected geometry checkpoint")
            weights=torch.load(path,weights_only=True,map_location=device)
            net=GeometryModel(previous["config"]).to(device).eval()
            net.load_state_dict(weights["model"])
            results[f"{name}_{seed}"]=swapped_queries(net,weights["stats"],rows,device)
    ex.save(RESULT/"query_swap.json",dict(method="swap query operands to another query of same task and history",
            order=["correct_query_mae","other_query_mae","support_jaccard"],results=results))
    print({k:v.get(4) for k,v in results.items()})


if __name__=="__main__":
    main()
