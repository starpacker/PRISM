"""Learn weights for physically unchanged GLE paths from selected-geometry risks."""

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

from prism.calibrated_modes import ADJUSTED_TASKS, AdjustedRegimeRollout
from prism.pair_measurement import SelectedPairGeometry
from scripts import run_atom_alignment as ex
from scripts.audit_contact_rollout_runtime import restore_bundle
from scripts.audit_edge_projection import encode
from scripts.audit_relation_bottleneck import cohort_files, read_protocol
from scripts.audit_relation_reachability import sample_components
from scripts.evaluate_regime_secondary import REGISTRY, read_development
from scripts.refine_atom_alignment import static_metadata
from scripts.regime_confirmation import paired_tasks
from scripts.summarize_regime_rollout import key, read
from scripts.train_contact_aware_support import score_saved
from scripts.train_relation_bottleneck import MIXTURE_SOURCE, RESULT, RUN, key_fields
from scripts.train_sparse_anchor_capacity import gather_support

CONFIG = Path("configs/regime_weight_calibration.toml")
AUDIT = RESULT/"adjusted"


def measure_modes(model, stats, cases, data, targets, seed):
    rng = torch.Generator(device=data.history.device).manual_seed(seed+26124740)
    priors, possible = [], []
    p = AUDIT/f"training_modes_{seed}.jsonl.gz"
    predictions = []
    with gzip.open(p,"wt") as out:
        for i in range(0,len(cases),32):
            part = slice(i,i+32)
            probability, conditional = sample_components(model,data.select(part),stats,rng)
            priors.append(probability)
            possible.append(conditional)
            for r, prior, event in zip(cases[part],probability,conditional,strict=True):
                body = key_fields(r)
                locked = targets[key(body)]
                if body["target"]!=locked["target"]:
                    raise ValueError("Cross-fitted teaching target differs in this window")
                preference = locked["probability"]
                predictions.append(preference)
                out.write(json.dumps(dict(**body,fold=locked["fold"],probability=preference,
                    prior=prior.tolist(),conditional=event.tolist()),allow_nan=False)+"\n")
    return np.concatenate(priors),np.concatenate(possible),np.asarray(predictions),ex.sha(p)


def fit_adjustment(model,data,observed,prior,conditional,probability,cfg,seed):
    start = time.monotonic()
    rng = np.random.default_rng(seed+26124798)
    opt = torch.optim.AdamW(model.adjustment.parameters(),lr=cfg["lr"],weight_decay=.001)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg["updates"],eta_min=.00015)
    prior = data.history.new_tensor(prior).clamp_min(1e-9)
    risk = data.history.new_tensor(conditional)
    actual = data.history.new_tensor(observed)
    targets = data.history.new_tensor(probability)
    logits = prior.log()
    source = (prior*risk).sum(-1)
    history = data.history.clone()
    log = []
    curve = {}
    groups = [torch.where(data.task==q)[0].cpu().numpy() for q in ADJUSTED_TASKS]
    for step in range(1,cfg["updates"]+1):
        i = np.asarray([rng.choice(groups[q]) for q in rng.integers(len(groups),size=cfg["batch"])])
        adjusted = model.adjusted_logits(logits[i],history[i],data.task[i],data.temp[i],data.time[i])
        after = adjusted.log_softmax(-1)
        predicted = (after.exp()*risk[i]).sum(-1)
        event = (predicted-actual[i]).square().mean()
        distill = (predicted-targets[i]).square().mean()
        retention = F.kl_div(after,prior[i],reduction="batchmean")
        loss = cfg["event_weight"]*event+cfg["teacher_weight"]*distill+cfg["prior_weight"]*retention
        if not loss.isfinite():
            raise FloatingPointError("Nonfinite mode calibration")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.adjustment.parameters(),2.)
        opt.step()
        lr.step()
        log.append([float(x.detach()) for x in (loss,event,distill,retention)])
        if step in cfg["checks"]:
            with torch.inference_mode():
                calibrated = model.adjusted_logits(logits,history,data.task,data.temp,data.time)
                prediction = (calibrated.softmax(-1)*risk).sum(-1)
                curve[step] = {q:[float(((x-actual).square()[data.task==q]).mean())
                                 for x in (source,prediction)] for q in ADJUSTED_TASKS}
            print(seed,"mixture calibration",step,curve[step],flush=True)
    return dict(seconds=time.monotonic()-start,losses=log,curve=curve)


def process(seed,device,proto,cfg,train,dev):
    torch.set_num_threads(1)
    torch.manual_seed(seed+26124744)
    start = time.monotonic()
    checkpoint = RUN/f"relation32_{seed}.pt"
    model,stats = restore_bundle(checkpoint,device)
    architecture = torch.load(checkpoint,map_location="cpu",weights_only=True)["architecture"]
    teacher = RUN/f"geometry_teacher_{seed}.jsonl.gz"
    teacher_sha = json.loads((RUN/f"geometry_teacher_{seed}.json").read_text())["sha256"]
    if teacher_sha!=ex.sha(teacher):
        raise ValueError("Changed training-only geometry teacher")
    coach = read(teacher)
    data = encode(model,train,device,proto["study"])
    prior,conditional,probability,mode_sha = measure_modes(model.dynamics,stats,train,data,coach,seed)
    model.geometry = SelectedPairGeometry(model.geometry,stats).to(device)
    adjust = AdjustedRegimeRollout(architecture["dimension"]).to(device)
    change = adjust.load_state_dict(model.dynamics.state_dict(),strict=False)
    if change.unexpected_keys or any(not k.startswith("adjustment.") and k!="adjusted_tasks"
                                     for k in change.missing_keys):
        raise ValueError("The unadjusted dynamics differs in architecture")
    adjust.requires_grad_(False)
    adjust.adjustment.requires_grad_(True)
    learned = fit_adjustment(adjust,data,[r[3] for r in train],prior,conditional,probability,cfg,seed)
    model.dynamics = adjust
    path = RUN/f"adjusted_{seed}.pt"
    design = architecture|dict(measured_pair=True,regime_adjustment=True)
    torch.save(dict(model=model.state_dict(),architecture=design,stats=stats.cpu()),path)
    ex.save(path.with_suffix(".json"),dict(seed=seed,fit=learned,sha256=ex.sha(path),
        source_sha256=ex.sha(checkpoint),teacher_sha256=teacher_sha,
        simulation_sha256=mode_sha,training_rows=len(train),seconds=time.monotonic()-start))
    model,stats = restore_bundle(path,device)
    sets = {k:gather_support(model.selector,v,device,proto["study"],training=False) for k,v in dev.items()}
    score_saved("adjusted",seed,model,sets,dev,stats,proto["cfg"],proto["study"],
                (model.latent_mean,model.latent_scale),result_dir=AUDIT)


def train():
    proto = read_protocol()
    cfg = tomllib.loads(CONFIG.read_text())
    frozen = MIXTURE_SOURCE/"protocol.json"
    if proto["train_protocol_sha256"]!=ex.sha(frozen):
        raise ValueError("Changed training registry")
    full = ex.cases(ex.read("train",ex.CFG["train_replicas"]),True)
    train = [full[i] for i in json.loads(frozen.read_text())["training_indexes"]
             if full[i][1].task in ADJUSTED_TASKS]
    del full
    db = json.loads(REGISTRY.read_text())
    dev = {"primary":ex.cases(ex.read("validation",[ex.CFG["validation_replica"]])),
           "secondary":ex.cases(read_development(db))}
    for cases in (train,*dev.values()):
        static_metadata(cases)
    AUDIT.mkdir(exist_ok=True)
    ex.save(AUDIT/"protocol.json",dict(config=cfg,config_sha256=ex.sha(CONFIG),code=subprocess.check_output(
        ["git","rev-parse","HEAD"],text=True).strip(), source_sha256=ex.sha(RUN/"protocol.json"),
        train_rows=len(train),history_ns=2,horizon_ns=16))
    ctx = mp.get_context("fork")
    workers = [ctx.Process(target=process,args=(seed,f"cuda:{i}",proto,cfg,train,dev))
               for i,seed in enumerate(proto["cfg"]["seeds"])]
    for p in workers:
        p.start()
    for p in workers:
        p.join()
    if any(p.exitcode!=0 for p in workers):
        raise RuntimeError(f"Mixture calibration workers exited {[p.exitcode for p in workers]}")


def summarize():
    protocol = read_protocol()
    evidence = {}
    for part,(spec,lock,field) in cohort_files().items():
        locked = read(lock)
        keys = sorted(locked)
        clusters = {s["system"]:s["cluster"] for s in spec}
        rows = [(k[0],clusters[k[0]],k[1],locked[k]["target"]) for k in keys]
        arms = []
        for origin,variant in ((RESULT/"measured","measured"),(AUDIT,"adjusted")):
            gathered = []
            for seed in protocol["cfg"]["seeds"]:
                tag = origin/f"{part}_{variant}_{seed}"
                archive = tag.with_suffix(".jsonl.gz")
                if ex.sha(archive)!=json.loads(tag.with_suffix(".json").read_text())["sha256"]:
                    raise ValueError("Changed rollout file after registration")
                r = read(archive)
                if r.keys()!=locked.keys() or any(r[k]["target"]!=locked[k]["target"] for k in keys):
                    raise ValueError("Mixture calibration changed task definitions or cases")
                gathered.append([r[k]["score"] for k in keys])
            arms.append(np.mean(gathered,axis=0))
        base,adjusted = arms
        paired = paired_tasks(rows,adjusted,base,draws_seed=26124995)
        expert = paired_tasks(rows,adjusted,[locked[k][field] for k in keys],draws_seed=26124997)
        evidence[part] = dict(against_measured=paired,against_specialist=expert)
        print(part,{q:round(r["gain"],5) for q,r in paired.items()},flush=True)
    ex.save(AUDIT/"summary.json",dict(history_ns=2,horizon_ns=16,cohorts=evidence))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize",action="store_true")
    torch.set_num_threads(1)
    if parser.parse_args().summarize:
        summarize()
    else:
        train()


if __name__ == "__main__":
    main()
