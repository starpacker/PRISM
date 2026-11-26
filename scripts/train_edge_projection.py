"""Paired fitting of relation-resolving projection and physically read free paths."""

import argparse
from copy import deepcopy
import gzip
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import time
import tomllib

import numpy as np
import torch

from prism.contact_aware_support import CONTACT_TASKS
from prism.edge_projection import SelectedEdgeGeometry
from scripts import run_atom_alignment as ex
from scripts.audit_contact_rollout_runtime import restore_bundle
from scripts.audit_contact_support_readout import edge_features
from scripts.evaluate_regime_secondary import REGISTRY, read_development
from scripts.refine_atom_alignment import static_metadata
from scripts.regime_confirmation import load_lock, paired_tasks
from scripts.summarize_mixture_calibration import summarize
from scripts.summarize_regime_rollout import read
from scripts.train_contact_aware_support import RESULT as PRIOR_RESULT, RUN as PRIOR, load_teachers, score_saved
from scripts.train_relational_rollout import matched_preview
from scripts.train_sparse_anchor_capacity import MIXTURE_SOURCE, fit_geometry, gather_support, project
from scripts.train_trajectory_distillation import RUN as DISTILLATION, crossfit_teacher, refit


CFG=Path("configs/edge_projection.toml")
RUN=Path("artifacts/edge_projection")
RESULT=Path("results/edge_projection")
ARMS=("source","anchor","edges")


def update_teachers(seed,rows,selection,device):
    t0=time.monotonic()
    teachers=load_teachers(seed,rows,device)
    old=json.loads((DISTILLATION/"protocol.json").read_text())
    clusters={r["system"]:r["cluster"] for r in ex.REG["folds"]["train"]}
    sequence_fold={cluster:int(fold) for fold,group in old["groups_by_fold"].items() for cluster in group}
    select=[i for i,row in enumerate(rows) if row[1].task in CONTACT_TASKS]
    indices=selection.index[select].cpu().numpy()
    subset=[rows[i] for i in select]
    x=np.stack([edge_features(row,np.unique(ids[ids>=0])) for row,ids in zip(subset,indices,strict=True)])
    outcome=np.asarray([y for *_,y in subset])
    tasks=np.asarray([q.task for _,q,_,_ in subset])
    fold=np.asarray([sequence_fold[clusters[tr.protein]] for tr,*_ in subset])
    estimates=crossfit_teacher(x,outcome,tasks,fold)
    teachers[select]=torch.as_tensor(estimates,device=device,dtype=teachers.dtype)
    p=RUN/f"edge_teacher_{seed}.jsonl.gz"
    with gzip.open(p,"wt") as out:
        for i,(tr,q,t,y) in enumerate(subset):
            r=dict(protein=tr.protein,replica=tr.replica,temp=tr.temp,task=q.task,query=q.key,origin=t,
                   outcome=y,fold=int(fold[i]),estimate=estimates[i].tolist())
            out.write(json.dumps(r,allow_nan=False)+"\n")
    scored=ex.score(estimates,outcome,tasks)
    ex.save(p.with_name(p.name.removesuffix(".jsonl.gz")+".json"),dict(sha256=ex.sha(p),rows=len(subset),
        seconds=time.monotonic()-t0,budget={q:int((tasks==q).sum()) for q in CONTACT_TASKS},
        score={q:float(scored[tasks==q].mean()) for q in CONTACT_TASKS}))
    return teachers


def worker(seed,device,cfg,study,train,cohorts):
    torch.set_num_threads(1)
    torch.manual_seed(seed+26117199)
    t0=time.monotonic()
    model,stats=restore_bundle(PRIOR/f"shared_relations_{seed}.pt",device)
    frozen=deepcopy(model.geometry)
    initial={k:v.clone() for k,v in model.dynamics.state_dict().items()}
    selections={name:gather_support(model.selector,rows,device,study,training=False)
                for name,rows in cohorts.items()}
    training=gather_support(model.selector,train,device,study,training=True)
    ex.save(RUN/f"cache_{seed}.json",dict(seconds=time.monotonic()-t0,rows=len(train)))
    print(seed,"cached hard support",round(time.monotonic()-t0,1),flush=True)
    teachers=update_teachers(seed,train,training,device)
    moments=model.latent_mean,model.latent_scale
    score_saved("source",seed,model,selections,cohorts,stats,cfg,study,moments,result_dir=RESULT)
    task=torch.arange(10,device=device)
    active=model.selector.gate(model.selector.base.prompt(task)).detach().squeeze(-1)>0.
    for arm in ("anchor","edges"):
        base=deepcopy(frozen)
        model.geometry=SelectedEdgeGeometry(base,active,stats,*moments,cfg["edge_channels"]).to(device) if arm=="edges" else base
        model.dynamics.load_state_dict(initial)
        print(seed,arm,"fitting geometry",flush=True)
        geom=fit_geometry(model.geometry,training,selections["preview"],stats,study,seed,model.capacity)
        fitted,latent,_=project(model.geometry,training,model.capacity,study,training=True,moments=moments)
        preview,_,_=project(model.geometry,selections["preview"],model.capacity,study,training=False,moments=moments)
        print(seed,arm,"fitting dynamics",flush=True)
        fit=refit(model.dynamics,fitted,latent,preview,cohorts["preview"],stats,teachers,cfg,study,seed,"distilled")
        path=RUN/f"{arm}_{seed}.pt"
        torch.save(dict(model=model.state_dict(),stats=stats.cpu(),edge_channels=cfg["edge_channels"],
                        active=active.cpu()),path)
        ex.save(path.with_suffix(".json"),dict(sha256=ex.sha(path),seed=seed,arm=arm,geometry=geom,dynamics=fit))
        score_saved(arm,seed,model,selections,cohorts,stats,cfg,study,moments,result_dir=RESULT)


def train_study():
    load_lock()
    old=PRIOR/"protocol.json"
    protocol=json.loads(old.read_text())
    if protocol["secondary_sha256"]!=ex.sha(REGISTRY):
        raise ValueError("Changed secondary development registry")
    plan=tomllib.loads(CFG.read_text())
    cfg=protocol["cfg"]|plan
    study=protocol["study"]|{k:v for k,v in plan.items() if k.startswith("geometry_")}
    training_source=MIXTURE_SOURCE/"protocol.json"
    indices=json.loads(training_source.read_text())["training_indexes"]
    corpus=ex.cases(ex.read("train",ex.CFG["train_replicas"]),True)
    train=[corpus[i] for i in indices]
    del corpus
    primary=ex.cases(ex.read("validation",[ex.CFG["validation_replica"]]))
    cohorts=dict(primary=primary,secondary=ex.cases(read_development(json.loads(REGISTRY.read_text()))),
                 preview=matched_preview(primary,72))
    for rows in (train,*cohorts.values()):
        static_metadata(rows)
    for p in (RUN,RESULT):
        p.mkdir(parents=True,exist_ok=True)
    ex.save(RUN/"protocol.json",dict(cfg=cfg,study=study,arms=ARMS,config_sha256=ex.sha(CFG),
        prior_protocol_sha256=ex.sha(old),train_protocol_sha256=ex.sha(training_source),
        secondary_sha256=ex.sha(REGISTRY),split_sha256=ex.sha(ex.MANIFEST),
        code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        rows=dict(train=len(train),**{k:len(v) for k,v in cohorts.items()}),history_ns=2,horizon_ns=16))
    ctx=mp.get_context("fork")
    jobs=[ctx.Process(target=worker,args=(s,f"cuda:{i}",cfg,study,train,cohorts))
          for i,s in enumerate(cfg["seeds"])]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join()
    if any(job.exitcode!=0 for job in jobs):
        raise RuntimeError(f"Edge projection workers exited {[job.exitcode for job in jobs]}")


def summarize_study():
    protocol=json.loads((RUN/"protocol.json").read_text())
    lock=Path("results/regime_rollout")
    info={"primary":(ex.REG["folds"]["validation"],lock/"locked_specialists_dev.jsonl.gz","score"),
          "secondary":(json.loads(REGISTRY.read_text())["validation"],
                       lock/"secondary_development/matched_scores.jsonl.gz","comparator")}
    result={}
    for cohort,(specs,path,field) in info.items():
        score=summarize(cohort,protocol,specs,path,field,result_dir=RESULT)
        reference=read(path)
        keys=sorted(reference)
        cluster={r["system"]:r["cluster"] for r in specs}
        ids=[(k[0],cluster[k[0]],k[1],reference[k]["target"]) for k in keys]
        seeds=protocol["cfg"]["seeds"]
        original=[read(PRIOR_RESULT/f"{cohort}_relations_{s}.jsonl.gz") for s in seeds]
        replay=[read(RESULT/f"{cohort}_source_{s}.jsonl.gz") for s in seeds]
        worst=max(abs(u[k]["score"]-v[k]["score"]) for u,v in zip(original,replay,strict=True) for k in keys)
        if worst>1.e-5:
            raise ValueError(f"Source replay changed by {worst}")
        comparison={}
        for arm in ("anchor","edges"):
            raw=[read(RESULT/f"{cohort}_{arm}_{s}.jsonl.gz") for s in seeds]
            comparison[arm]=np.mean([[x[k]["score"] for k in keys] for x in raw],axis=0)
        contrasts=paired_tasks(ids,comparison["edges"],comparison["anchor"],draws_seed=26117311)
        result[cohort]=dict(scores=score,edge_over_anchor=contrasts,source_replay_delta=worst)
        print(cohort,{k:round(v["gain"],5) for k,v in contrasts.items()},flush=True)
    ex.save(RESULT/"summary.json",dict(scope="development only",history_ns=2,horizon_ns=16,cohorts=result))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize",action="store_true")
    if parser.parse_args().summarize:
        summarize_study()
    else:
        train_study()
