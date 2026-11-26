"""Replay physical trajectories and probe retained information after edge projection."""

import argparse
from collections import defaultdict
from dataclasses import replace
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch

from prism.contact_aware_support import CONTACT_TASKS
from scripts import run_atom_alignment as ex
from scripts.analyze_atom_alignment import bootstrap_ci
from scripts.audit_contact_rollout_runtime import assemble_bundle, restore_bundle
from scripts.audit_distilled_trajectories import LEADS, audit_paths, rate_means
from scripts.audit_mixture_bottleneck import features, fit, predict
from scripts.audit_sparse_anchor_forecaster import project_development
from scripts.evaluate_regime_secondary import REGISTRY, load_weights, read_development
from scripts.refine_atom_alignment import static_metadata
from scripts.regime_confirmation import paired_tasks
from scripts.summarize_regime_rollout import key, read
from scripts.train_edge_projection import ARMS, MIXTURE_SOURCE, PRIOR, RESULT, RUN
from scripts.train_mixture_calibration import evaluate


def restore(arm,seed,device,*,export=False):
    original=PRIOR/f"shared_relations_{seed}.pt"
    if arm=="source":
        return restore_bundle(original,device)
    architecture=json.loads(original.with_suffix(".json").read_text())["architecture"]
    fitted=RUN/f"{arm}_{seed}.pt"
    candidate=load_weights(fitted,device)
    if arm=="edges":
        architecture["edge_channels"]=candidate["edge_channels"]
    package=dict(model=candidate["model"],stats=candidate["stats"],architecture=architecture)
    if export and arm=="edges":
        path=RUN/f"shared_edges_{seed}.pt"
        torch.save(package,path)
        ex.save(path.with_suffix(".json"),dict(seed=seed,architecture=architecture,
             sha256=ex.sha(path),fit_sha256=ex.sha(fitted),scope="development candidate"))
        return restore_bundle(path,device)
    return assemble_bundle(package,device)


def encode(model,rows,device,study):
    cached,_=project_development(model,rows,device,study["projection_batch"],
                                 geometry_batch=study["geometry_batch"])
    return cached


def audit_paths_study(protocol,reg,rows,device):
    cfg,study=protocol["cfg"],protocol["study"]
    cluster={r["system"]:r["cluster"] for r in reg["validation"]}
    folder=RESULT/"path_audit"
    folder.mkdir(exist_ok=True)
    score,rates,records=defaultdict(list),defaultdict(list),[]
    for seed in cfg["seeds"]:
        for arm in ARMS:
            start=time.monotonic()
            model,stats=restore(arm,seed,device,export=True)
            projected=encode(model,rows,device,study)
            original=read(RESULT/f"secondary_{arm}_{seed}.jsonl.gz")
            raw=folder/f"{arm}_{seed}.jsonl.gz"
            forecasts,means=audit_paths(model.dynamics,projected,rows,stats,seed,cfg,original,raw)
            if original.keys()!=forecasts.keys():
                raise ValueError("Development forecast keys changed")
            keys=sorted(original)
            delta=max(abs(original[k]["score"]-forecasts[k][-1]) for k in keys)
            score[arm].append(np.asarray([forecasts[k] for k in keys]))
            rates[arm].append(np.asarray([means[k] for k in keys]))
            records.append(dict(arm=arm,seed=seed,rows=len(rows),sha256=ex.sha(raw),
                worst_score_delta=float(delta),seconds=time.monotonic()-start))
            print("path audit",arm,seed,round(time.monotonic()-start,1),"max",delta,flush=True)
    scores={k:np.mean(v,axis=0) for k,v in score.items()}
    mean_rate={k:np.mean(v,axis=0) for k,v in rates.items()}
    summary={}
    for i,lead in enumerate(LEADS):
        ids=[(k[0],cluster[k[0]],k[1],mean_rate["source"][j,0,i]) for j,k in enumerate(keys)]
        summary[lead]=dict(edges_over_anchor=paired_tasks(ids,scores["edges"][:,i],scores["anchor"][:,i],
                                                         draws_seed=26117426+lead))
    ex.save(folder/"summary.json",dict(scope="48-domain development path diagnostics",leads_ns=LEADS,
        records=records,comparisons=summary,means={k:rate_means(v,keys,cluster) for k,v in mean_rate.items()}))


def pair_probe(protocol,reg,rows,device):
    start=time.monotonic()
    subset=[r for r in rows if r[1].task in CONTACT_TASKS]
    p=MIXTURE_SOURCE/"protocol.json"
    if ex.sha(p)!=protocol["train_protocol_sha256"]:
        raise ValueError("Changed training audit source")
    corpus=ex.cases(ex.read("train",ex.CFG["train_replicas"]),True)
    train=[corpus[i] for i in json.loads(p.read_text())["training_indexes"] if corpus[i][1].task in CONTACT_TASKS]
    del corpus
    static_metadata(train)
    cfg,study=protocol["cfg"],protocol["study"]
    ty=np.asarray([r[3] for r in train])
    tq=np.asarray([r[1].task for r in train])
    dy=np.asarray([r[3] for r in subset])
    dq=np.asarray([r[1].task for r in subset])
    reg_file=Path("results/regime_rollout/secondary_development/matched_scores.jsonl.gz")
    baseline=read(reg_file)
    cluster={r["system"]:r["cluster"] for r in reg["validation"]}
    raw=RESULT/"compressed_probe.jsonl.gz"
    result=defaultdict(lambda:defaultdict(lambda:defaultdict(lambda:defaultdict(list))))
    with gzip.open(raw,"wt") as out:
        for seed in cfg["seeds"]:
            for arm in ("anchor","edges"):
                model,_=restore(arm,seed,device)
                fit_z=features(encode(model,train,device,study))
                dev_z=features(encode(model,subset,device,study))
                for q in CONTACT_TASKS:
                    case=dq==q
                    fitted=fit(fit_z[tq==q],ty[tq==q],q)
                    scored=ex.score(predict(fitted,dev_z[case],q),dy[case],dq[case])
                    for (tr,query,t,y),value in zip((r for r in subset if r[1].task==q),scored,strict=True):
                        r=dict(protein=tr.protein,query=query.key,task=q,temp=tr.temp,replica=tr.replica,
                               origin=t,seed=seed,arm=arm,target=y,score=float(value))
                        locked=baseline[key(r)]
                        if abs(locked["target"]-y)>1.e-12:
                            raise ValueError("Locked outcomes changed")
                        b=locked["comparator"]
                        result[q][arm][cluster[tr.protein]][tr.protein].append((float(value),b))
                        out.write(json.dumps(dict(**r,specialist=b),allow_nan=False)+"\n")
                print("projected probe",arm,seed,round(time.monotonic()-start,1),flush=True)
    evidence={}
    for q,models in result.items():
        cohort=sorted(models["anchor"])
        avg={m:np.asarray([np.mean([np.mean(v,axis=0) for v in g[k].values()],axis=0)
                           for k in cohort]) for m,g in models.items()}
        delta=avg["anchor"][:,0]-avg["edges"][:,0]
        evidence[q]=dict(anchor=float(avg["anchor"][:,0].mean()),edges=float(avg["edges"][:,0].mean()),
            specialist=float(avg["anchor"][:,1].mean()),paired_ci95=bootstrap_ci(delta,26117526+q))
    ex.save(RESULT/"compressed_probe.json",dict(scope="48-domain direct diagnostic",rows=len(subset),
        train_rows=len(train),sha256=ex.sha(raw),scores=evidence,seconds=time.monotonic()-start))


def memory_study(protocol,reg,rows,device):
    cfg,study=protocol["cfg"],protocol["study"]
    cluster={r["system"]:r["cluster"] for r in reg["validation"]}
    directory=RESULT/"history_audit"
    directory.mkdir(exist_ok=True)
    seeds=cfg["seeds"]
    values=defaultdict(list)
    evidence=[]
    for seed in seeds:
        model,stats=restore("edges",seed,device)
        coded=encode(model,rows,device,study)
        earlier=coded.history.clone()
        earlier[:,0]=earlier[:,1]
        current=coded.history[:,-1:].expand_as(coded.history).contiguous()
        raw=read(RESULT/f"secondary_edges_{seed}.jsonl.gz")
        keys=sorted(raw)
        values["observed"].append(np.asarray([raw[k]["score"] for k in keys]))
        for name,history in (("without_oldest_motion",earlier),("position_only",current)):
            start=time.monotonic()
            path=directory/f"{name}_{seed}.jsonl.gz"
            altered=replace(coded,history=history)
            evaluate(model.dynamics,altered,rows,stats,seed,cfg,path)
            records=read(path)
            if records.keys()!=raw.keys():
                raise ValueError("History ablation changed the development cases")
            values[name].append(np.asarray([records[k]["score"] for k in keys]))
            evidence.append(dict(seed=seed,arm=name,rows=len(rows),sha256=ex.sha(path),
                                 seconds=time.monotonic()-start))
            print("history audit",seed,name,flush=True)
    average={arm:np.mean(seq,axis=0) for arm,seq in values.items()}
    ids=[(k[0],cluster[k[0]],k[1],raw[k]["target"]) for k in keys]
    out={a:paired_tasks(ids,average["observed"],average[a],draws_seed=26117582)
         for a in ("without_oldest_motion","position_only")}
    ex.save(directory/"summary.json",dict(scope="48-domain development projected history interventions",
        arms=out,records=evidence))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--probe",action="store_true")
    mode.add_argument("--memory",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    protocol=json.loads((RUN/"protocol.json").read_text())
    if ex.sha(REGISTRY)!=protocol["secondary_sha256"]:
        raise ValueError("Changed development registry")
    conf=json.loads(REGISTRY.read_text())
    rows=ex.cases(read_development(conf))
    static_metadata(rows)
    action=pair_probe if args.probe else memory_study if args.memory else audit_paths_study
    action(protocol,conf,rows,"cuda:0")


if __name__=="__main__":
    main()
