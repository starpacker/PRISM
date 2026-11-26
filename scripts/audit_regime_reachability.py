"""Separate the normalized drift limit from failure to learn state transitions."""

import argparse
from collections import defaultdict
import gzip
import json
import time

import numpy as np
import torch

from prism.mixture_calibration import hard_event
from scripts import run_atom_alignment as ex
from scripts.audit_edge_projection import encode, restore
from scripts.evaluate_regime_secondary import REGISTRY, read_development
from scripts.refine_atom_alignment import static_metadata
from scripts.train_edge_projection import RESULT, RUN
from scripts.train_regime_rollout import decode


@torch.inference_mode()
def reach(model, stats, data, seed):
    batch=len(data.task)
    device=data.history.device
    logits,shift,_=model.components(data.history,data.task,data.temp,data.time)
    rng=torch.Generator(device=device).manual_seed(seed)
    u=torch.rand(batch,64,device=device,generator=rng)
    mode=(u[...,None]>logits.softmax(-1).cumsum(-1)[:,None]).sum(-1).clamp_max(3)
    noise=torch.randn(batch,64,16,32,2,device=device,generator=rng)
    future=model(data.history,data.task,data.temp,16,64,regime=mode,noise=noise,origin=data.time)
    origin=data.history[:,None,-1:].expand(-1,64,-1,-1)
    applied=shift[torch.arange(batch,device=device)[:,None],mode]
    free=future.clone()
    deltas=(3.*torch.ones_like(applied[...,0]))
    deltas[...,0]=1.5
    forecasts=[]
    for factor in (1.,1.5,2.,None):
        adjustment=deltas-applied[...,0] if factor is None else (factor-1.)*applied[...,0]
        free[...,0]=future[...,0]+adjustment
        physical=decode(torch.cat((origin,free),dim=2),stats,data.task)
        forecasts.append(hard_event(physical,data.task).float().mean(1))
    regime=torch.arange(4,device=device).repeat_interleave(16)[None].expand(batch,-1)
    counterfactual=model(data.history,data.task,data.temp,16,64,regime=regime,noise=noise,origin=data.time)
    physical=decode(torch.cat((origin,counterfactual),dim=2),stats,data.task)
    conditional=hard_event(physical,data.task).float().reshape(batch,4,16).mean(-1)
    weight=logits.softmax(-1)
    mixture=(conditional*weight).sum(-1)
    forecasts.extend((1.-weight[:,0],mixture,*conditional.unbind(-1)))
    return torch.stack(forecasts,dim=1).cpu().numpy()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm",choices=("source","edges"),default="source")
    arm=parser.parse_args().arm
    torch.set_num_threads(1)
    start=time.monotonic()
    p=json.loads((RUN/"protocol.json").read_text())
    if p["secondary_sha256"]!=ex.sha(REGISTRY):
        raise ValueError("Changed development cohort")
    rows=[r for r in ex.cases(read_development(json.loads(REGISTRY.read_text()))) if r[1].task==6]
    static_metadata(rows)
    y=np.array([r[-1] for r in rows])
    fields=("original","drift_x1p5","drift_x2","upper_envelope",
            "declared_event","stratified_event","realized_given_mode0","realized_given_mode1",
            "realized_given_mode2","realized_given_mode3")
    all_rates=[]
    targets=[]
    path=RESULT/f"reachability_{arm}.jsonl.gz"
    with gzip.open(path,"wt") as stream:
        for seed in p["cfg"]["seeds"]:
            model,stats=restore(arm,seed,"cuda:0")
            threshold=float((.25-stats[6,0,0])/stats[6,1,0])
            encoded=encode(model,rows,"cuda:0",p["study"])
            forecasts=np.concatenate([reach(model.dynamics,stats,encoded.select(slice(i,i+64)),seed+i+26117651)
                                      for i in range(0,len(rows),64)])
            all_rates.append(forecasts)
            targets.append(threshold)
            for (tr,q,t,target),r in zip(rows,forecasts,strict=True):
                stream.write(json.dumps(dict(protein=tr.protein,task=q.task,query=q.key,temp=tr.temp,
                    replica=tr.replica,origin=t,target=target,seed=seed,**dict(zip(fields,r.tolist(),strict=True))),
                    allow_nan=False)+"\n")
    rates=np.stack(all_rates)
    groups=defaultdict(list)
    for i,(tr,*_) in enumerate(rows):
        groups[tr.protein].append(i)
    def average(x):
        return np.stack([x[:,i].mean(axis=(0,1)) for i in groups.values()]).mean(axis=0).tolist()
    evidence=dict(scope="48-domain counterfactual diagnostic for network loss",arm=arm,rows=len(rows),
        score_names=fields,probability=average(rates),
        brier=average((rates[:,:,:6]-y[None,:,None])**2),
        observed=float(average(y[None,:])),threshold_in_training_scales=targets,
        positive_with_at_least_one_reachable_draw=float(np.mean(rates[:,y==1,3]>0)),
        mean_upper_probability_at_positive=float(rates[:,y==1,3].mean()),
        sha256=ex.sha(path),seconds=time.monotonic()-start)
    ex.save(RESULT/f"reachability_{arm}.json",evidence)
    print(evidence,flush=True)


if __name__=="__main__":
    main()
