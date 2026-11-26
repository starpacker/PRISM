"""Evaluate when forecast events happen, and how errors change along the path."""

from collections import defaultdict
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch

from prism.trajectory_distillation import endpoint_draws
from scripts import run_atom_alignment as ex
from scripts.audit_sparse_anchor_forecaster import from_saved, project_development
from scripts.evaluate_regime_secondary import REGISTRY, load_weights, read_development
from scripts.refine_atom_alignment import static_metadata
from scripts.regime_confirmation import paired_tasks
from scripts.summarize_regime_rollout import key, read
from scripts.train_mixture_calibration import sample_paths
from scripts.train_regime_rollout import decode
from scripts.train_trajectory_distillation import ARMS, RESULT, RUN


LEADS = (4,8,12,16)


@torch.inference_mode()
def audit_paths(model, encoded, rows, stats, seed, cfg, original, raw):
    model.eval()
    batch = cfg["evaluation_batch"]
    device = encoded.history.device
    random = torch.Generator(device=device).manual_seed(seed+223)
    draws = cfg["scoring_draws"]
    scores, means = {}, {}
    with gzip.open(raw,"wt") as out:
        for offset in range(0,len(rows),batch):
            sample = encoded.select(slice(offset,offset+batch))
            future,_ = sample_paths(model,sample.history,sample.task,sample.temp,sample.time,draws,random)
            present = sample.history[:,None,-1:].expand(-1,draws,-1,-1)
            generated = decode(torch.cat((present,future),2),stats,sample.task)
            truths = np.stack([endpoint_draws(sample.truth[:,None],sample.task,lead)[:,0].cpu().numpy()
                               for lead in LEADS],axis=1)
            forecasts = [endpoint_draws(generated,sample.task,lead).cpu().numpy() for lead in LEADS]
            task = sample.task.cpu().numpy()
            scored = np.stack([ex.score(paths,truths[:,i],task) for i,paths in enumerate(forecasts)],axis=1)
            average = np.stack([paths.mean(1) for paths in forecasts],axis=1)
            for i,(tr,q,origin,_) in enumerate(rows[offset:offset+batch]):
                record = dict(protein=tr.protein,replica=tr.replica,temp=tr.temp,task=q.task,origin=origin,query=q.key)
                k = key(record)
                previous = original[k]
                if abs(previous["score"]-scored[i,-1])>1.e-5 or abs(previous["target"]-truths[i,-1])>1.e-5:
                    raise ValueError(f"Final prediction could not be replayed: {k}")
                scores[k] = scored[i]
                means[k] = np.stack((truths[i],average[i]))
                out.write(json.dumps(dict(**record,target=truths[i].tolist(),mean=average[i].tolist(),
                                          score=scored[i].tolist()),allow_nan=False)+"\n")
    return scores,means


def rate_means(values, keys, cluster):
    grouped = defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for k,value in zip(keys,values,strict=True):
        group = grouped[k[1]][cluster[k[0]]][k[0]]
        group.append(value)
    return {task:np.stack([np.mean([np.mean(v,axis=0) for v in proteins.values()],axis=0)
                           for proteins in groups.values()]).mean(axis=0).tolist()
            for task,groups in grouped.items()}


def main():
    start = time.monotonic()
    torch.set_num_threads(1)
    protocol=json.loads((RUN/"protocol.json").read_text())
    cfg=protocol["cfg"]
    registry=json.loads(REGISTRY.read_text())
    rows=ex.cases(read_development(registry))
    static_metadata(rows)
    cluster={r["system"]:r["cluster"] for r in registry["validation"]}
    paired, rates, records = defaultdict(list), defaultdict(list), []
    folder=RESULT/"path_audit"
    folder.mkdir(exist_ok=True)
    for seed in cfg["seeds"]:
        model,stats=from_saved(cfg["anchor_arm"],seed,"cuda:0")
        projected,_=project_development(model,rows,"cuda:0",protocol["study"]["projection_batch"])
        for arm in ARMS:
            t0=time.monotonic()
            dynamics=load_weights(RUN/f"{arm}_{seed}.pt","cuda:0")
            model.dynamics.load_state_dict(dynamics["model"])
            original=read(RESULT/f"secondary_{arm}_{seed}.jsonl.gz")
            raw=folder/f"{arm}_{seed}.jsonl.gz"
            forecasts,means=audit_paths(model.dynamics,projected,rows,stats,seed,cfg,original,raw)
            if original.keys()!=forecasts.keys():
                raise ValueError("Forecast keys changed during audit")
            cases=sorted(original)
            paired[arm].append(np.asarray([forecasts[k] for k in cases]))
            rates[arm].append(np.asarray([means[k] for k in cases]))
            records.append(dict(arm=arm,seed=seed,rows=len(rows),sha256=ex.sha(raw),seconds=time.monotonic()-t0))
            print("path audit",arm,seed,round(time.monotonic()-t0,1),flush=True)
    paired={k:np.mean(v,axis=0) for k,v in paired.items()}
    rates={k:np.mean(v,axis=0) for k,v in rates.items()}
    summary={}
    for i,lead in enumerate(LEADS):
        ids=[(k[0],cluster[k[0]],k[1],rates["frozen"][j,0,i]) for j,k in enumerate(cases)]
        summary[lead] = dict(
            distilled_vs_frozen=paired_tasks(ids,paired["distilled"][:,i],paired["frozen"][:,i],draws_seed=26115981),
            distilled_vs_continued=paired_tasks(ids,paired["distilled"][:,i],paired["continued"][:,i],draws_seed=26115981),
        )
    ex.save(folder/"summary.json",dict(scope="48-domain development path diagnostics",leads_ns=LEADS,
        records=records,comparisons=summary,means={k:rate_means(v,cases,cluster) for k,v in rates.items()},
        seconds=time.monotonic()-start))


if __name__=="__main__":
    main()
