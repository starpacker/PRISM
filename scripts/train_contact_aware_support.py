"""Compare learned complete-edge selection to matched original single-atom routing."""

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
import torch.nn.functional as F

from prism.contact_aware_support import ContactAwareSelector, contact_proposals, relation_supervision
from prism.relational_rollout import canonical_roles
from scripts import run_atom_alignment as ex
from scripts.audit_anchor_contact_coverage import aggregate, measure_case
from scripts.audit_sparse_anchor_forecaster import from_saved
from scripts.evaluate_regime_secondary import REGISTRY, load_weights, read_development
from scripts.refine_atom_alignment import extras, static_metadata
from scripts.regime_confirmation import load_lock, paired_tasks
from scripts.summarize_mixture_calibration import summarize
from scripts.summarize_regime_rollout import read
from scripts.train_mixture_calibration import evaluate
from scripts.train_relational_rollout import matched_preview
from scripts.train_sparse_anchor_capacity import (
    MIXTURE_SOURCE, RUN as CAPACITY_RUN, coverage, fit_geometry, gather_support, optimize,
    project, random_batch, support_examples,
)
from scripts.train_trajectory_distillation import RESULT as PARENT_RESULT, RUN as PARENT, refit

CFG = Path("configs/contact_aware_support.toml")
RUN = Path("artifacts/contact_aware_support")
RESULT = Path("results/contact_aware_support")
ARMS = ("source", "matched", "relations")


def fit_selector(actor, rows, device, cfg, seed):
    t0 = time.monotonic()
    rng = np.random.default_rng(seed+2273)
    groups = ex.training_set_index(rows)
    actor.base.requires_grad_(False)
    opt = torch.optim.AdamW([*actor.gate.parameters(),*actor.edge_score.parameters()],lr=cfg["route_lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg["route_updates"],eta_min=.00025)
    loss_trace = []
    for step in range(1,cfg["route_updates"]+1):
        batch = [rows[i] for i in random_batch(rng,groups,cfg["route_batch"])]
        xyz,elem,resid,role,task,_ = ex.batch(batch,device)
        role = canonical_roles(role,task)
        meta = extras(batch,device)
        graph = contact_proposals(xyz,elem,resid,role,meta["reference"],meta["names"])
        expected,edge = relation_supervision(task,graph.native,graph.roles[...,0],
                                             graph.roles[...,1],graph.valid)
        gate,score = actor.rank(task,graph)
        selector_loss = F.binary_cross_entropy_with_logits(gate,expected.to(gate.dtype))
        active = graph.valid & expected[:,None]
        positive,negative = active & edge,active & ~edge
        relation_loss = ((F.softplus(-score)*positive).sum()/positive.sum().clamp_min(1)
                         +(F.softplus(score)*negative).sum()/negative.sum().clamp_min(1))
        loss = selector_loss + relation_loss
        optimize(loss,actor,opt,sched)
        loss_trace.append([float(loss.detach()),float(selector_loss.detach()),float(relation_loss.detach())])
        if step in cfg["route_checks"]:
            print(seed,"selector",step,loss_trace[-1],flush=True)
    task = torch.arange(10,device=device)
    gate = actor.gate(actor.base.prompt(task)).squeeze(-1).sigmoid().detach().tolist()
    return dict(seconds=time.monotonic()-t0,losses=loss_trace,gate=gate)


def load_teachers(seed, rows, device):
    path = PARENT/f"teacher_{seed}.jsonl.gz"
    meta = json.loads((PARENT/f"teacher_{seed}.json").read_text())
    if ex.sha(path)!=meta["sha256"]:
        raise ValueError("Teacher artifact changed")
    with gzip.open(path,"rt") as stream:
        data = [json.loads(line) for line in stream]
    estimates = []
    for record,(tr,q,t,y) in zip(data,rows,strict=True):
        key = (tr.protein,q.task,q.key,tr.replica,tr.temp,t,y)
        if tuple(record[k] for k in ("protein","task","query","replica","temp","origin","target"))!=key:
            raise ValueError("Training or teacher row alignment changed")
        estimates.append(record["estimate"])
    return torch.tensor(estimates,device=device)


def contacts_for_support(name,seed,rows,selected):
    rng = np.random.default_rng(26116291)
    subset = [(row,i) for i,row in enumerate(rows) if row[1].task in (1,6)]
    index = selected.index[[i for _,i in subset]].cpu().numpy()
    path = RESULT/f"coverage_{name}_{seed}.jsonl.gz"
    result = []
    with gzip.open(path,"wt") as stream:
        for (row,_),ids in zip(subset,index,strict=True):
            record = measure_case(row,ids,rng)
            result.append(record)
            stream.write(json.dumps(record,allow_nan=False)+"\n")
    return dict(metrics=aggregate(result),all_tasks=coverage(selected,rows,selected.index.shape[-1]),
                rows=len(result),sha256=ex.sha(path))


def score_saved(name,seed,holder,sets,cohorts,stats,cfg,study,moments,*,result_dir=RESULT):
    model = holder.dynamics
    for cohort in ("primary","secondary"):
        start = time.monotonic()
        encoded,_,_ = project(holder.geometry,sets[cohort],holder.capacity,study,
                              training=False,moments=moments)
        tag = result_dir/f"{cohort}_{name}_{seed}"
        raw = tag.with_suffix(".jsonl.gz")
        scores,paths = evaluate(model,encoded,cohorts[cohort],stats,seed,cfg,raw)
        ex.save(tag.with_suffix(".json"),dict(scores=scores,rows=len(cohorts[cohort]),
            seconds=time.monotonic()-start,sha256=ex.sha(raw)))
        if cohort=="primary":
            examples = support_examples(holder.geometry,sets[cohort],cohorts[cohort],holder.capacity)
            with gzip.open(result_dir/f"paths_{name}_{seed}.json.gz","wt") as out:
                json.dump({q:dict(**record,support=examples[q]) for q,record in paths.items()},
                          out,allow_nan=False)
        print(seed,cohort,name,"native, pair, contact, network",
              *[round(scores[q][0],6) for q in (1,4,5,6)],flush=True)


def worker(seed,device,cfg,study,rows,cohorts):
    torch.set_num_threads(1)
    torch.manual_seed(seed+26116405)
    holder,stats = from_saved(cfg["anchor_arm"],seed,device)
    dynamics = load_weights(PARENT/f"distilled_{seed}.pt",device)["model"]
    geometry = {k:v.clone() for k,v in holder.geometry.state_dict().items()}
    original = holder.selector
    width = original.prompt(torch.tensor([1],device=device)).shape[-1]
    selector = ContactAwareSelector(original,width,edge_width=cfg["edge_width"],
                                    reuse_penalty=cfg["reuse_penalty"]).to(device)
    route_details = fit_selector(selector,rows,device,cfg,seed)
    selector.eval()
    selector_checkpoint = RUN/f"selector_{seed}.pt"
    torch.save(selector.state_dict(),selector_checkpoint)
    ex.save(selector_checkpoint.with_suffix(".json"),dict(seed=seed,sha256=ex.sha(selector_checkpoint),
                                                          **route_details))
    teacher = load_teachers(seed,rows,device)
    for name,router in (("matched",original),("relations",selector)):
        start = time.monotonic()
        holder.geometry.load_state_dict(geometry)
        holder.dynamics.load_state_dict(dynamics)
        sets = {key:gather_support(router,cases,device,study,training=False) for key,cases in cohorts.items()}
        training = gather_support(router,rows,device,study,training=True)
        print(seed,name,"support encoded",round(time.monotonic()-start,1),flush=True)
        info = contacts_for_support(name,seed,cohorts["secondary"],sets["secondary"])
        info["encoding_seconds"] = time.monotonic()-start
        ex.save(RESULT/f"coverage_{name}_{seed}.json",info)
        if name=="matched":
            score_saved("source",seed,holder,sets,cohorts,stats,cfg,study,(holder.latent_mean,holder.latent_scale))
        geom = fit_geometry(holder.geometry,training,sets["preview"],stats,study,seed,holder.capacity)
        fitted,latent,moments = project(holder.geometry,training,holder.capacity,study,training=True,
                                      moments=(holder.latent_mean,holder.latent_scale))
        val,_,_ = project(holder.geometry,sets["preview"],holder.capacity,study,training=False,moments=moments)
        fit = refit(holder.dynamics,fitted,latent,val,cohorts["preview"],stats,teacher,cfg,study,seed,"distilled")
        p = RUN/f"{name}_{seed}.pt"
        torch.save(dict(geometry=holder.geometry.state_dict(),dynamics=holder.dynamics.state_dict(),
                        stats=stats.cpu(),moments=[v.cpu() for v in moments]),p)
        ex.save(p.with_suffix(".json"),dict(seed=seed,sha256=ex.sha(p),geometry=geom,dynamics=fit))
        score_saved(name,seed,holder,sets,cohorts,stats,cfg,study,moments)
        del sets,training,fitted,latent,val


def train():
    load_lock()
    base = CAPACITY_RUN/"protocol.json"
    old = PARENT/"protocol.json"
    capacity,prior = (json.loads(p.read_text()) for p in (base,old))
    if prior["anchor_protocol_sha256"]!=ex.sha(base) or capacity["secondary_sha256"]!=ex.sha(REGISTRY):
        raise ValueError("Changed source or development protocol")
    plan = tomllib.loads(CFG.read_text())
    cfg = prior["cfg"] | plan
    study = capacity["study"] | {k:v for k,v in plan.items() if k.startswith("geometry_")}
    source = MIXTURE_SOURCE/"protocol.json"
    if prior["train_protocol_sha256"]!=ex.sha(source) or capacity["split_sha256"]!=ex.sha(ex.MANIFEST):
        raise ValueError("Changed training protocol")
    indices = json.loads(source.read_text())["training_indexes"]
    data = ex.cases(ex.read("train",ex.CFG["train_replicas"]),True)
    rows = [data[i] for i in indices]
    del data
    primary = ex.cases(ex.read("validation",[ex.CFG["validation_replica"]]))
    secondary = ex.cases(read_development(json.loads(REGISTRY.read_text())))
    cohorts = dict(primary=primary,secondary=secondary,preview=matched_preview(primary,72))
    for t in (rows,*cohorts.values()):
        static_metadata(t)
    for p in (RUN,RESULT):
        p.mkdir(parents=True,exist_ok=True)
    ex.save(RUN/"protocol.json",dict(cfg=cfg,study=study,arms=ARMS,config_sha256=ex.sha(CFG),
        code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        source_sha256=ex.sha(old),secondary_sha256=ex.sha(REGISTRY),
        rows=dict(train=len(rows),**{k:len(v) for k,v in cohorts.items()}),history_ns=2,horizon_ns=16))
    ctx = mp.get_context("fork")
    jobs = [ctx.Process(target=worker,args=(seed,f"cuda:{i}",cfg,study,rows,cohorts))
            for i,seed in enumerate(cfg["seeds"])]
    for p in jobs:
        p.start()
    for p in jobs:
        p.join()
    if any(p.exitcode!=0 for p in jobs):
        raise RuntimeError(f"Contact-aware workers exited {[p.exitcode for p in jobs]}")


def report():
    protocol = json.loads((RUN/"protocol.json").read_text())
    old = Path("results/regime_rollout")
    cohorts = {
        "primary":(ex.REG["folds"]["validation"],old/"locked_specialists_dev.jsonl.gz","score"),
        "secondary":(json.loads(REGISTRY.read_text())["validation"],
                     old/"secondary_development/matched_scores.jsonl.gz","comparator"),
    }
    evidence = {}
    for cohort,(specs,path,field) in cohorts.items():
        scores = summarize(cohort,protocol,specs,path,field,result_dir=RESULT)
        cluster = {r["system"]:r["cluster"] for r in specs}
        experts = read(path)
        keys = sorted(experts)
        ids = [(k[0],cluster[k[0]],k[1],experts[k]["target"]) for k in keys]
        seed_scores = {}
        replay = []
        for arm in ARMS:
            raw = [read(RESULT/f"{cohort}_{arm}_{s}.jsonl.gz") for s in protocol["cfg"]["seeds"]]
            seed_scores[arm] = np.mean([[r[k]["score"] for k in keys] for r in raw],axis=0)
            if arm=="source":
                original = [read(PARENT_RESULT/f"{cohort}_distilled_{s}.jsonl.gz")
                            for s in protocol["cfg"]["seeds"]]
                replay.extend(abs(a[k]["score"]-b[k]["score"]) for a,b in zip(raw,original,strict=True) for k in keys)
        if max(replay)>1.e-5:
            raise ValueError(f"Source replay changed by {max(replay)}")
        paired = paired_tasks(ids,seed_scores["relations"],seed_scores["matched"],draws_seed=26116591)
        evidence[cohort] = dict(scores=scores,relation_over_matched=paired,source_replay_delta=max(replay))
        print(cohort,{key:round(item["gain"],5) for key,item in paired.items()},flush=True)
    ex.save(RESULT/"summary.json",dict(scope="development only",history_ns=2,horizon_ns=16,cohorts=evidence))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize",action="store_true")
    if parser.parse_args().summarize:
        report()
    else:
        train()
