"""Cross-fit endpoint teachers and train matched, path-only anchor continuations."""

import argparse
import gzip
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import time
import tomllib

import numpy as np
from sklearn.model_selection import GroupKFold
import torch
from torch.nn import functional as F

from prism.mixture_calibration import calibration_terms, mixture_crps
from prism.regime_coherence import component_balance, component_loss
from prism.regime_rollout import regime_labels
from prism.trajectory_distillation import event_prefix_loss, teacher_loss
from scripts import run_atom_alignment as ex
from scripts.audit_mixture_bottleneck import features, fit, predict
from scripts.audit_sparse_anchor_forecaster import from_saved, project_development
from scripts.evaluate_regime_secondary import REGISTRY, read_development
from scripts.refine_atom_alignment import static_metadata
from scripts.regime_confirmation import load_lock, paired_tasks
from scripts.summarize_mixture_calibration import summarize
from scripts.summarize_regime_rollout import read
from scripts.train_mixture_calibration import evaluate, weights_and_paths
from scripts.train_regime_rollout import decode
from scripts.train_relational_rollout import matched_preview
from scripts.train_sparse_anchor_capacity import (
    MIXTURE_SOURCE, RESULT as ANCHOR_RESULT, RUN as ANCHOR_RUN, gather_support,
    optimize, project, random_batch, rows_by_task,
)


CFG = Path("configs/trajectory_distillation.toml")
RUN = Path("artifacts/trajectory_distillation")
RESULT = Path("results/trajectory_distillation")
ARMS = ("frozen", "continued", "distilled")


def grouped_folds(groups, count):
    """Assign each training sequence cluster entirely to one teacher scoring fold."""
    fold = np.full(len(groups), -1, dtype=np.int64)
    for i, (_, held) in enumerate(GroupKFold(count).split(groups, groups=groups)):
        fold[held] = i
    if (fold < 0).any():
        raise ValueError("Every row must have a teacher fold")
    return fold


def crossfit_teacher(x, y, task, fold, *, fit=fit, predict=predict):
    """Return eight quantiles per continuous task or a replicated event probability."""
    prediction = np.full((len(task), 8), np.nan, dtype=np.float32)
    for k in np.unique(fold):
        for q in np.unique(task):
            target = (fold == k) & (task == q)
            fitting = (fold != k) & (task == q)
            if not target.any():
                continue
            if not fitting.any():
                raise ValueError(f"No training rows for task {q}, fold {k}")
            if q not in ex.CONT and np.unique(y[fitting]).size == 1:
                value = np.full((target.sum(),1), y[fitting][0])
            else:
                value = predict(fit(x[fitting], y[fitting], q), x[target], q)
            prediction[target] = np.sort(value, axis=-1)
    if not np.isfinite(prediction).all():
        raise ValueError("Invalid cross-fitted prediction")
    return prediction


def teacher_record(train, rows, folds, seed):
    start = time.monotonic()
    tasks = train.task.cpu().numpy()
    y = np.asarray([row[3] for row in rows])
    output = crossfit_teacher(features(train), y, tasks, folds)
    path = RUN / f"teacher_{seed}.jsonl.gz"
    with gzip.open(path, "wt") as stream:
        for i, (tr, q, t, target) in enumerate(rows):
            stream.write(json.dumps(dict(protein=tr.protein, task=q.task, replica=tr.replica,
                temp=tr.temp, origin=t, query=q.key, target=target, fold=int(folds[i]),
                estimate=output[i].tolist()), allow_nan=False) + "\n")
    oof = ex.score(output,y,tasks)
    ex.save(RUN / f"teacher_{seed}.json", dict(rows=len(rows), seconds=time.monotonic()-start,
        sha256=ex.sha(path), oof_score={q: float(oof[tasks==q].mean()) for q in range(10)}))
    print(seed, "cross-fitted training teacher", round(time.monotonic()-start,1), flush=True)
    return torch.as_tensor(output, device=train.history.device)


def refit(model, train, latent, preview, preview_rows, stats, teachers, cfg, study, seed, arm):
    started = time.monotonic()
    rng = np.random.default_rng(seed+17492)
    torch.manual_seed(seed+17247)
    groups = rows_by_task(train)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=.0005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["updates"], eta_min=.000085)
    labels = regime_labels(train.truth, train.task, stats[train.task,1,0])
    weights = stats.new_tensor([*cfg["weights"][:4],0.,0.])
    conditional = cfg.get("component_weights")
    balance = component_balance(train.task,labels) if conditional else None
    component_weights = stats.new_tensor(conditional) if conditional else None
    trace, curve = [], []
    for step in range(1,cfg["updates"]+1):
        model.train()
        idx = random_batch(rng, groups, cfg["batch_size"])
        batch = train.select(idx)
        logits, probability, latent_path = weights_and_paths(model,batch,cfg["draws_per_regime"])
        paths = decode(latent_path,stats,batch.task)
        temperature = np.interp(step,(0,cfg["updates"]),cfg["temperature"])
        base = torch.stack(calibration_terms(paths,batch.truth,batch.task,probability,
                                             stats,temperature),dim=-1).mean(0)
        latent_score = mixture_crps(latent_path[:,:,study["geometry_leads"],2:],latent[idx],probability).mean()
        mode_loss = F.cross_entropy(logits,labels[idx])
        extra = teacher_loss(paths,batch.task,probability,stats[:,1,0],teachers[idx],temperature)
        continuous = torch.isin(batch.task,batch.task.new_tensor(ex.CONT))
        if cfg.get("teacher_exclude_tasks"):
            excluded = torch.isin(batch.task,batch.task.new_tensor(cfg["teacher_exclude_tasks"]))
            extra = extra.masked_fill(excluded,0.)
        distill = (extra*torch.where(continuous,*cfg["teacher_weights"])).mean()
        loss = (weights*base).sum() + study["latent_loss_weight"]*latent_score + cfg["class_weight"]*mode_loss
        if arm == "distilled":
            loss = loss + distill
        prefix = None
        if cfg.get("prefix_leads"):
            prefix=event_prefix_loss(paths,batch.truth,batch.task,probability,cfg["prefix_leads"],temperature)
            loss=loss+cfg["prefix_weight"]*prefix
        additional=[]
        if cfg.get("mode_teacher_weight"):
            modeled=1.-logits.softmax(-1)[:,0]
            prior=(modeled-teachers[idx,0]).square().masked_fill(continuous,0.).mean()
            loss=loss+cfg["mode_teacher_weight"]*prior
            additional.append(float(prior.detach()))
        if conditional:
            parts=component_loss(paths,batch.truth,batch.task,labels[idx],stats[batch.task,1,0],
                                 balance[idx],cfg["component_leads"],cfg["component_dwell"],temperature)
            loss=loss+(parts*component_weights).sum()
            additional.extend(parts.detach().tolist())
        optimize(loss,model,opt,schedule)
        trace.append([float(loss.detach()),*base.detach().tolist(),float(latent_score.detach()),
                      float(mode_loss.detach()),float(distill.detach())])
        if prefix is not None:
            trace[-1].append(float(prefix.detach()))
        trace[-1].extend(additional)
        if step in cfg["checks"]:
            score,_ = evaluate(model,preview,preview_rows,stats,seed,cfg)
            curve.append(dict(step=step,metrics=score))
            print(seed,arm,step,"pair, contact, network",*[round(score[q][0],6) for q in (4,5,6)],flush=True)
    return dict(seconds=time.monotonic()-started,losses=trace,curve=curve)


def worker(seed, device, protocol, train_rows, folds, cohorts):
    torch.set_num_threads(1)
    cfg, study = protocol["cfg"], protocol["study"]
    begin = time.monotonic()
    holder, stats = from_saved(cfg["anchor_arm"],seed,device)
    selected = gather_support(holder.selector,train_rows,device,study,training=True)
    train, latent, _ = project(holder.geometry, selected, holder.capacity, study, training=True,
                               moments=(holder.latent_mean,holder.latent_scale))
    del selected
    encoded = {name:project_development(holder,rows,device,study["projection_batch"])[0]
               for name,rows in cohorts.items()}
    ex.save(RUN / f"encoding_{seed}.json", dict(seconds=time.monotonic()-begin,
        train_rows=len(train_rows),cohort_rows={k:len(v) for k,v in cohorts.items()}))
    print(seed,"encoded legal past and training targets",round(time.monotonic()-begin,1),flush=True)
    teacher = teacher_record(train,train_rows,folds,seed)
    # Each comparison is restarted from the same immutable fitted dynamics.
    original = {k:v.clone() for k,v in holder.dynamics.state_dict().items()}
    for arm in ARMS:
        model = holder.dynamics
        model.load_state_dict(original)
        detail = dict(seconds=0.)
        if arm != "frozen":
            detail = refit(model,train,latent,encoded["preview"],cohorts["preview"],
                           stats,teacher,cfg,study,seed,arm)
        checkpoint = RUN / f"{arm}_{seed}.pt"
        torch.save(dict(model=model.state_dict()), checkpoint)
        ex.save(checkpoint.with_suffix(".json"),dict(seed=seed,arm=arm,sha256=ex.sha(checkpoint),**detail))
        for name in ("primary","secondary"):
            start = time.monotonic()
            tag = RESULT / f"{name}_{arm}_{seed}"
            raw = tag.with_suffix(".jsonl.gz")
            meters, paths = evaluate(model,encoded[name],cohorts[name],stats,seed,cfg,raw)
            ex.save(tag.with_suffix(".json"),dict(scores=meters,rows=len(cohorts[name]),
                seconds=time.monotonic()-start,sha256=ex.sha(raw)))
            if name == "primary":
                with gzip.open(RESULT / f"paths_{arm}_{seed}.json.gz","wt") as out:
                    json.dump(paths,out,allow_nan=False)
            print(seed,name,arm,"pair, contact, network",*[round(meters[q][0],6) for q in (4,5,6)],flush=True)


def train_study():
    anchor = ANCHOR_RUN / "protocol.json"
    protocol = json.loads(anchor.read_text())
    main = MIXTURE_SOURCE / "protocol.json"
    load_lock()  # Check locked baselines and registries without opening confirmation trajectories.
    if protocol["parent_sha256"] != ex.sha(main) or protocol["split_sha256"] != ex.sha(ex.MANIFEST):
        raise ValueError("Changed training inputs")
    if protocol["secondary_sha256"] != ex.sha(REGISTRY):
        raise ValueError("Changed secondary development split")
    cfg = protocol["cfg"] | tomllib.loads(CFG.read_text())
    training_indices = json.loads(main.read_text())["training_indexes"]
    cases = ex.cases(ex.read("train",ex.CFG["train_replicas"]),True)
    training_rows = [cases[i] for i in training_indices]
    del cases
    cluster = {r["system"]:r["cluster"] for r in ex.REG["folds"]["train"]}
    groups = np.asarray([cluster[tr.protein] for tr,*_ in training_rows])
    folds = grouped_folds(groups,cfg["teacher_folds"])
    groups_by_fold = {int(i):sorted(set(groups[folds==i].tolist())) for i in np.unique(folds)}
    primary = ex.cases(ex.read("validation",[ex.CFG["validation_replica"]]))
    secondary = ex.cases(read_development(json.loads(REGISTRY.read_text())))
    cohorts = dict(primary=primary,secondary=secondary,preview=matched_preview(primary,72))
    for rows in (training_rows,*cohorts.values()):
        static_metadata(rows)
    for directory in (RUN,RESULT):
        directory.mkdir(parents=True,exist_ok=True)
    saved = dict(cfg=cfg,study=protocol["study"],code=subprocess.check_output(
        ["git","rev-parse","HEAD"],text=True).strip(), cfg_sha256=ex.sha(CFG),
        anchor_protocol_sha256=ex.sha(anchor), train_protocol_sha256=ex.sha(main),
        history_ns=2,horizon_ns=16,arms=ARMS, training_rows=len(training_rows),
        groups_by_fold=groups_by_fold,cohorts={k:len(v) for k,v in cohorts.items()})
    ex.save(RUN/"protocol.json",saved)
    context = mp.get_context("fork")
    jobs = [context.Process(target=worker,args=(s,f"cuda:{i}",saved,training_rows,folds,cohorts))
            for i,s in enumerate(cfg["seeds"])]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join()
    if any(job.exitcode != 0 for job in jobs):
        raise RuntimeError(f"Trajectory distillation workers exited {[job.exitcode for job in jobs]}")


def summarize_study():
    protocol = json.loads((RUN/"protocol.json").read_text())
    lock = Path("results/regime_rollout")
    comparators = {
        "primary":(ex.REG["folds"]["validation"],lock/"locked_specialists_dev.jsonl.gz","score"),
        "secondary":(json.loads(REGISTRY.read_text())["validation"],
                     lock/"secondary_development/matched_scores.jsonl.gz","comparator"),
    }
    output = {}
    for name,(specs,raw,file_key) in comparators.items():
        result = summarize(name,protocol,specs,raw,file_key,result_dir=RESULT)
        seeds = protocol["cfg"]["seeds"]
        old = [read(ANCHOR_RESULT/f"{name}_{protocol['cfg']['anchor_arm']}_{s}.jsonl.gz") for s in seeds]
        replay = [read(RESULT/f"{name}_frozen_{s}.jsonl.gz") for s in seeds]
        cases = sorted(replay[0])
        comparator = read(raw)
        if any(set(r)!=set(cases) for r in old):
            raise ValueError("Frozen replay window mismatch")
        error = max(abs(a[k]["score"]-b[k]["score"]) for a,b in zip(old,replay,strict=True) for k in cases)
        if error > 1e-5:
            raise ValueError(f"Frozen rollout did not replay: {error}")
        cluster = {row["system"]:row["cluster"] for row in specs}
        ids = [(k[0],cluster[k[0]],k[1],comparator[k]["target"]) for k in cases]
        values = {}
        for arm in ("continued","distilled"):
            records = [read(RESULT/f"{name}_{arm}_{s}.jsonl.gz") for s in seeds]
            values[arm] = np.mean([[r[k]["score"] for k in cases] for r in records],axis=0)
        contrast = paired_tasks(ids,values["distilled"],values["continued"],draws_seed=26115773)
        output[name] = dict(results=result,distilled_over_continued=contrast,frozen_replay_max_delta=error)
        print(name,{k:round(v["gain"],4) for k,v in contrast.items()},flush=True)
    ex.save(RESULT/"summary.json",dict(scope="matched development",history_ns=2,horizon_ns=16,cohorts=output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize",action="store_true")
    if parser.parse_args().summarize:
        summarize_study()
    else:
        train_study()
