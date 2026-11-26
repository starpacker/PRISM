"""Compare fitted regime priors with additional in-regime path supervision."""

import argparse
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
from scripts import run_atom_alignment as ex
from scripts.audit_contact_rollout_runtime import restore_bundle
from scripts.evaluate_regime_secondary import REGISTRY, read_development
from scripts.refine_atom_alignment import static_metadata
from scripts.regime_confirmation import load_lock, paired_tasks
from scripts.summarize_mixture_calibration import summarize
from scripts.summarize_regime_rollout import read
from scripts.train_contact_aware_support import load_teachers, score_saved
from scripts.train_edge_projection import RESULT as PARENT_RESULT, RUN as PARENT
from scripts.train_relational_rollout import matched_preview
from scripts.train_sparse_anchor_capacity import MIXTURE_SOURCE, gather_support, project
from scripts.train_trajectory_distillation import refit


CFG=Path("configs/coherent_regime_rollout.toml")
RUN=Path("artifacts/coherent_regime")
RESULT=Path("results/coherent_regime")
ARMS=("source","calibrated","coherent")


def teachers_for(seed,rows,device):
    values=load_teachers(seed,rows,device)
    old=PARENT/f"edge_teacher_{seed}"
    path=old.with_suffix(".jsonl.gz")
    note=json.loads(old.with_suffix(".json").read_text())
    if note["sha256"]!=ex.sha(path):
        raise ValueError("Edge teacher predictions changed")
    with gzip.open(path,"rt") as f:
        records=[json.loads(line) for line in f]
    keep=[i for i,r in enumerate(rows) if r[1].task in CONTACT_TASKS]
    for i,r in zip(keep,records,strict=True):
        tr,q,t,y=rows[i]
        key=(tr.protein,q.task,q.key,tr.replica,tr.temp,t,y)
        if tuple(r[k] for k in ("protein","task","query","replica","temp","origin","outcome"))!=key:
            raise ValueError("Teacher predictions do not align")
    values[keep]=torch.tensor([r["estimate"] for r in records],device=device,dtype=values.dtype)
    return values


def worker(seed,device,config,study,train_rows,cohorts):
    torch.set_num_threads(1)
    start=time.monotonic()
    parent=PARENT/f"shared_edges_{seed}.pt"
    model,stats=restore_bundle(parent,device)
    original={k:v.clone() for k,v in model.dynamics.state_dict().items()}
    tensors={name:gather_support(model.selector,rows,device,study,training=False)
             for name,rows in cohorts.items()}
    training=gather_support(model.selector,train_rows,device,study,training=True)
    moments=model.latent_mean,model.latent_scale
    train,latent,_=project(model.geometry,training,model.capacity,study,training=True,moments=moments)
    preview,_,_=project(model.geometry,tensors["preview"],model.capacity,study,training=False,moments=moments)
    del training
    teacher=teachers_for(seed,train_rows,device)
    ex.save(RUN/f"encoding_{seed}.json",dict(seconds=time.monotonic()-start,rows=len(train_rows)))
    print(seed,"cached allowed history and training targets",round(time.monotonic()-start,1),flush=True)
    score_saved("source",seed,model,tensors,cohorts,stats,config,study,moments,result_dir=RESULT)
    arch=json.loads(parent.with_suffix(".json").read_text())["architecture"]
    for arm in ("calibrated","coherent"):
        model.dynamics.load_state_dict(original)
        cfg=config.copy()
        if arm=="calibrated":
            cfg.pop("component_weights")
        print(seed,arm,"fitting",flush=True)
        detail=refit(model.dynamics,train,latent,preview,cohorts["preview"],stats,teacher,cfg,study,seed,"distilled")
        path=RUN/f"{arm}_{seed}.pt"
        torch.save(dict(model=model.state_dict(),stats=stats.cpu(),architecture=arch),path)
        ex.save(path.with_suffix(".json"),dict(seed=seed,arm=arm,sha256=ex.sha(path),**detail))
        score_saved(arm,seed,model,tensors,cohorts,stats,config,study,moments,result_dir=RESULT)


def train_study():
    load_lock()
    prev=PARENT/"protocol.json"
    old=json.loads(prev.read_text())
    if old["secondary_sha256"]!=ex.sha(REGISTRY) or old["split_sha256"]!=ex.sha(ex.MANIFEST):
        raise ValueError("Changed development or training cohort")
    base=MIXTURE_SOURCE/"protocol.json"
    if old["train_protocol_sha256"]!=ex.sha(base):
        raise ValueError("Changed training indices")
    cfg=old["cfg"]|tomllib.loads(CFG.read_text())
    corpus=ex.cases(ex.read("train",ex.CFG["train_replicas"]),True)
    train=[corpus[i] for i in json.loads(base.read_text())["training_indexes"]]
    del corpus
    primary=ex.cases(ex.read("validation",[ex.CFG["validation_replica"]]))
    cohorts=dict(primary=primary,secondary=ex.cases(read_development(json.loads(REGISTRY.read_text()))),
                 preview=matched_preview(primary,72))
    for rows in (train,*cohorts.values()):
        static_metadata(rows)
    for p in (RUN,RESULT):
        p.mkdir(parents=True,exist_ok=True)
    study=old["study"]
    ex.save(RUN/"protocol.json",dict(cfg=cfg,study=study,arms=ARMS,config_sha256=ex.sha(CFG),
        source_sha256=ex.sha(prev),train_protocol_sha256=ex.sha(base),
        secondary_sha256=ex.sha(REGISTRY),split_sha256=ex.sha(ex.MANIFEST),
        code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        rows=dict(train=len(train),**{k:len(v) for k,v in cohorts.items()}),history_ns=2,horizon_ns=16))
    ctx=mp.get_context("fork")
    workers=[ctx.Process(target=worker,args=(s,f"cuda:{i}",cfg,study,train,cohorts))
             for i,s in enumerate(cfg["seeds"])]
    for p in workers:
        p.start()
    for p in workers:
        p.join()
    if any(p.exitcode!=0 for p in workers):
        raise RuntimeError(f"Coherent-regime workers exited {[p.exitcode for p in workers]}")


def summarize_study():
    protocol=json.loads((RUN/"protocol.json").read_text())
    path=Path("results/regime_rollout")
    info={"primary":(ex.REG["folds"]["validation"],path/"locked_specialists_dev.jsonl.gz","score"),
          "secondary":(json.loads(REGISTRY.read_text())["validation"],
                       path/"secondary_development/matched_scores.jsonl.gz","comparator")}
    result={}
    for cohort,(specs,reference,field) in info.items():
        score=summarize(cohort,protocol,specs,reference,field,result_dir=RESULT)
        locked=read(reference)
        keys=sorted(locked)
        cluster={r["system"]:r["cluster"] for r in specs}
        ids=[(k[0],cluster[k[0]],k[1],locked[k]["target"]) for k in keys]
        seeds=protocol["cfg"]["seeds"]
        prior=[read(PARENT_RESULT/f"{cohort}_edges_{s}.jsonl.gz") for s in seeds]
        frozen=[read(RESULT/f"{cohort}_source_{s}.jsonl.gz") for s in seeds]
        worst=max(abs(a[k]["score"]-b[k]["score"]) for a,b in zip(prior,frozen,strict=True) for k in keys)
        if worst>1.e-5:
            raise ValueError(f"Source replay changed by {worst}")
        values={}
        for arm in ("calibrated","coherent"):
            raw=[read(RESULT/f"{cohort}_{arm}_{s}.jsonl.gz") for s in seeds]
            values[arm]=np.mean([[r[k]["score"] for k in keys] for r in raw],axis=0)
        comparison=paired_tasks(ids,values["coherent"],values["calibrated"],draws_seed=26117863)
        result[cohort]=dict(scores=score,coherent_over_calibrated=comparison,source_replay_delta=worst)
        print(cohort,{k:round(v["gain"],5) for k,v in comparison.items()},flush=True)
    ex.save(RESULT/"summary.json",dict(scope="development only",history_ns=2,horizon_ns=16,cohorts=result))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize",action="store_true")
    if parser.parse_args().summarize:
        summarize_study()
    else:
        train_study()
