"""Audit actual mode behavior and reproduce full trajectories from bundled weights."""

import argparse
from collections import defaultdict
import gzip
import json
import time

import numpy as np
import torch

from prism.regime_rollout import CONTINUOUS, longest_dwell, regime_labels
from scripts import run_atom_alignment as ex
from scripts.audit_contact_rollout_runtime import restore_bundle
from scripts.audit_distilled_trajectories import LEADS, audit_paths, rate_means
from scripts.audit_edge_projection import encode
from scripts.evaluate_regime_secondary import REGISTRY, read_development
from scripts.refine_atom_alignment import static_metadata
from scripts.regime_confirmation import paired_tasks
from scripts.summarize_regime_rollout import read
from scripts.train_coherent_regime import ARMS, PARENT, RESULT, RUN
from scripts.train_regime_rollout import decode


def restore(arm,seed,device):
    path=PARENT/f"shared_edges_{seed}.pt" if arm=="source" else RUN/f"{arm}_{seed}.pt"
    return restore_bundle(path,device)


def path_study(protocol,reg,rows,device):
    cfg,study=protocol["cfg"],protocol["study"]
    groups={r["system"]:r["cluster"] for r in reg["validation"]}
    out=RESULT/"path_audit"
    out.mkdir(exist_ok=True)
    scores,means,records=defaultdict(list),defaultdict(list),[]
    for seed in cfg["seeds"]:
        cached=None
        for arm in ARMS:
            start=time.monotonic()
            model,stats=restore(arm,seed,device)
            if cached is None:
                cached=encode(model,rows,device,study)
            original=read(RESULT/f"secondary_{arm}_{seed}.jsonl.gz")
            path=out/f"{arm}_{seed}.jsonl.gz"
            a,b=audit_paths(model.dynamics,cached,rows,stats,seed,cfg,original,path)
            if a.keys()!=original.keys():
                raise ValueError("Path audit changed development windows")
            keys=sorted(a)
            scores[arm].append(np.asarray([a[k] for k in keys]))
            means[arm].append(np.asarray([b[k] for k in keys]))
            delta=max(abs(a[k][-1]-original[k]["score"]) for k in keys)
            records.append(dict(arm=arm,seed=seed,rows=len(keys),sha256=ex.sha(path),
                                worst_score_delta=float(delta),seconds=time.monotonic()-start))
            print("paths",arm,seed,"max delta",delta,flush=True)
    scores={k:np.mean(v,axis=0) for k,v in scores.items()}
    means={k:np.mean(v,axis=0) for k,v in means.items()}
    stats={}
    for i,lead in enumerate(LEADS):
        rows=[(k[0],groups[k[0]],k[1],means["source"][j,0,i]) for j,k in enumerate(keys)]
        stats[lead]=paired_tasks(rows,scores["coherent"][:,i],scores["calibrated"][:,i],draws_seed=26118228+lead)
    ex.save(out/"summary.json",dict(scope="48-domain path diagnostic",leads_ns=LEADS,
        records=records,coherent_over_calibrated=stats,means={k:rate_means(v,keys,groups) for k,v in means.items()}))


@torch.inference_mode()
def semantics(model,stats,encoded,seed,lengths):
    logits,_,_=model.components(encoded.history,encoded.task,encoded.temp,encoded.time)
    b,_,d=encoded.history.shape
    device=encoded.history.device
    rng=torch.Generator(device=device).manual_seed(seed)
    regime=torch.arange(4,device=device).repeat_interleave(16)[None].expand(b,-1)
    noise=torch.randn((b,64,16,d,2),device=device,generator=rng)
    y=model(encoded.history,encoded.task,encoded.temp,16,64,regime=regime,noise=noise,origin=encoded.time)
    current=encoded.history[:,None,-1:].expand(-1,64,-1,-1)
    decoded=decode(torch.cat((current,y),dim=2),stats,encoded.task)
    realized=regime_labels(decoded.flatten(0,1),encoded.task.repeat_interleave(64),
                           stats[encoded.task,1,0].repeat_interleave(64))
    rates=torch.nn.functional.one_hot(realized,4).float().reshape(b,4,16,4).mean(2)
    truth=regime_labels(encoded.truth,encoded.task,stats[encoded.task,1,0])
    ticks=encoded.task.new_tensor(lengths)
    dwell=longest_dwell(decoded.flatten(0,1),encoded.task.repeat_interleave(64)).reshape(b,4,16)
    measured=longest_dwell(encoded.truth,encoded.task)
    per_mode_survival=(dwell[...,None]>=ticks).float().mean(2)
    predicted=(per_mode_survival*logits.softmax(-1)[...,None]).sum(1)
    observed=(measured[:,None]>=ticks).float()
    return tuple(v.cpu().numpy() for v in (logits.softmax(-1),rates,truth,observed,predicted))


def semantics_study(protocol,rows,device,arms):
    study=protocol["study"]
    rows=[r for r in rows if r[1].task not in CONTINUOUS]
    folder=RESULT/"component_audit"
    folder.mkdir(exist_ok=True)
    result,records={},[]
    lengths=protocol["cfg"]["component_dwell"]
    for seed in protocol["cfg"]["seeds"]:
        cached=None
        for arm in arms:
            start=time.monotonic()
            model,stats=restore(arm,seed,device)
            if cached is None:
                cached=encode(model,rows,device,study)
            path=folder/f"{arm}_{seed}.jsonl.gz"
            by_task=defaultdict(lambda:defaultdict(list))
            with gzip.open(path,"wt") as stream:
                for j in range(0,len(rows),64):
                    part=rows[j:j+64]
                    batch=cached.select(slice(j,j+64))
                    expected,observed,truth,survival,prob=semantics(model.dynamics,stats,batch,
                                                                   seed+j+26118115,lengths)
                    for (tr,q,t,y),prior,actual,reg,dwell,pred in zip(
                            part,expected,observed,truth,survival,prob,strict=True):
                        true=np.eye(4)[reg]
                        realized=prior @ actual
                        brier=(pred-dwell)**2
                        measure=np.r_[true,prior,realized,np.diagonal(actual),actual[reg,reg],dwell,pred,brier]
                        by_task[q.task][tr.protein].append(measure)
                        stream.write(json.dumps(dict(protein=tr.protein,task=q.task,query=q.key,origin=t,
                           temp=tr.temp,replica=tr.replica,true_mode=int(reg),prior=prior.tolist(),
                           realized_mode=realized.tolist(),conditional=actual.tolist(),
                           true_dwell_survival=dwell.tolist(),generated_dwell_survival=pred.tolist(),
                           dwell_brier=brier.tolist()),allow_nan=False)+"\n")
            result[f"{arm}_{seed}"]={q:np.mean([np.mean(x,axis=0) for x in cases.values()],axis=0).tolist()
                                      for q,cases in by_task.items()}
            records.append(dict(arm=arm,seed=seed,rows=len(rows),sha256=ex.sha(path),
                                seconds=time.monotonic()-start))
            print("component behavior",arm,seed,round(time.monotonic()-start,1),flush=True)
    scores={arm:{q:np.mean([result[f"{arm}_{s}"][q] for s in protocol["cfg"]["seeds"]],axis=0).tolist()
                 for q in result[f"{arm}_{protocol['cfg']['seeds'][0]}"]} for arm in arms}
    file="summary.json" if tuple(arms)==ARMS else "source.json"
    ex.save(folder/file,dict(scope="48-domain stratified physical mode diagnostic",
        measurement=["actual_mode_fraction[4]","predicted_prior[4]","generated_mode_fraction[4]",
                     "conditional_match_rate[4]","conditional_match_at_true_mode",
                     "dwell_truth[4]","dwell_generated[4]","dwell_brier[4]"],
        dwell_lengths_ns=lengths,scores=scores,records=records))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--components",action="store_true")
    parser.add_argument("--source",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    protocol=json.loads((RUN/"protocol.json").read_text())
    if ex.sha(REGISTRY)!=protocol["secondary_sha256"]:
        raise ValueError("Changed development registry")
    reg=json.loads(REGISTRY.read_text())
    rows=ex.cases(read_development(reg))
    static_metadata(rows)
    if args.components or args.source:
        semantics_study(protocol,rows,"cuda:0",("source",) if args.source else ARMS)
    else:
        path_study(protocol,reg,rows,"cuda:0")


if __name__=="__main__":
    main()
