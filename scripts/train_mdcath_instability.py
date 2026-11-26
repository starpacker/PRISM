"""Fit the fixed-cohort mdCATH geometry and structural-instability experiment."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import tomllib

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import torch

from prism.instability_data import TASKS, event_outcome, load_dataset
from prism.instability_model import InstabilityModel
from scripts.audit_data import dump

MODES = ("conditioned", "universal", "markov", "small")
SEEDS = (26112706, 26112707)


def protocol():
    root = Path("data/splits")
    raw = (root/"mdcath_instability_cohort.json").read_bytes()
    manifest = json.loads(raw)
    cfg = tomllib.loads(Path("configs/mdcath_instability.toml").read_text())
    if cfg != manifest["config"] or manifest["global_sha256"] != sha256((root/"global_canonical.json").read_bytes()).hexdigest():
        raise ValueError("frozen configuration or registry changed")
    path = Path(tomllib.loads(Path("configs/local.toml").read_text())["paths"]["mdcath"])
    return manifest["cohort"], cfg, path, sha256(raw).hexdigest()


def batch(data, size, h, steps, rng):
    x, s, temp, task, y = [], [], [], [], []
    while len(y)<size:
        trace = data[rng.integers(len(data))]
        if len(trace.features)<h+steps:
            continue
        start = 0 if rng.random() < .6 else rng.integers(len(trace.features)-h-steps+1)
        q = 3 if rng.random()<.45 else rng.integers(3)
        labels = trace.labels[start:start+h+steps,q]
        if not np.isfinite(labels).all():
            continue
        x.append(trace.features[start:start+h+steps])
        s.append(trace.static)
        temp.append((trace.temperature-320)/130)
        task.append(q)
        y.append(labels)
    return (torch.from_numpy(np.stack(x)), torch.from_numpy(np.stack(s)), torch.tensor(temp,dtype=torch.float32),
            torch.tensor(task,dtype=torch.long), torch.from_numpy(np.stack(y)))


def criterion(model, batch_data, h, cfg):
    frames, static, temp, task, y = batch_data
    attention, context, query = model.setup(static,temp,task)
    z = model.encode(frames,static,attention)
    length = frames.shape[1]-h
    clean,scale = model.evolve(z[:,:h],context,length)
    generated,_ = model.evolve(z[:,:h],context,length,torch.randn_like(clean))
    predicted = model.decode(clean,query,task)
    noisy = model.decode(generated,query,task)
    readout = model.decode(z,query,task)
    one_step = ((z[:,h].detach()-clean[:,0])/scale[:,0]).square().mean()*.5 + scale[:,0].log().mean()
    target = y[:,h:]
    auxiliary = (readout-y).square().mean()
    trajectory = (target-predicted).square().mean()
    sample = (target-noisy).square().mean()
    latent = (clean-z[:,h:].detach()).square().mean()
    event = (task==3) & (y[:,h-1] < cfg["threshold"])
    if event.any():
        dwell = cfg["dwell_frames"]
        cutoff = cfg["threshold"]
        pred = noisy[event].unfold(1,dwell,1).amin(-1).amax(-1)
        truth = (target[event].unfold(1,dwell,1).amin(-1).amax(-1)>=cutoff).float()
        risk = torch.nn.functional.binary_cross_entropy_with_logits(16*(pred-cutoff),truth)
    else:
        risk = trajectory.new_zeros(())
    return .7*auxiliary+1.8*trajectory+.15*sample+.08*latent+.025*one_step+.12*risk


def train_model(mode, data, cfg, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = InstabilityModel(cfg["groups"],cfg["slots"],mode)
    opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0005)
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg["epochs"],eta_min=.0002)
    history = []
    for epoch in range(cfg["epochs"]):
        costs = []
        for update in range(cfg["batches_per_epoch"]):
            steps = (8,cfg["fit_rollout_steps"],24)[update%3]
            item = batch(data,cfg["batch_size"],cfg["history_frames"],steps,rng)
            loss = criterion(model,item,cfg["history_frames"],cfg)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{mode}: {epoch} {update}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5)
            opt.step()
            costs.append(float(loss.detach()))
        anneal.step()
        history.append(float(np.mean(costs)))
        if (epoch+1)%10==0:
            print(seed,mode,epoch+1,round(history[-1],5),flush=True)
    return model,history


def baseline_features(trace, end, h, *, privileged):
    temp = (trace.temperature-320)/130
    if privileged:
        y = trace.labels[end-h+1:end+1,3]
        x = (y,np.diff(y))
    else:
        x = (trace.features[end-h+1:end+1].ravel(), trace.static.ravel())
    return np.concatenate(([temp,end/100],*x)).astype(np.float32)


def fit_baselines(data,cfg):
    result = {}
    for horizon in cfg["horizons_ns"]:
        x1,x2,y = [],[],[]
        for trace in data:
            for end in range(2,min(len(trace.features)-horizon,70),8):
                risk, hit = event_outcome(trace.labels[:,3],end,horizon,cfg["threshold"],cfg["dwell_frames"])
                if risk:
                    x1.append(baseline_features(trace,end,cfg["history_frames"],privileged=False))
                    x2.append(baseline_features(trace,end,cfg["history_frames"],privileged=True))
                    y.append(hit)
        result[horizon] = {
            name: HistGradientBoostingClassifier(max_iter=140,l2_regularization=2.,
                                                  min_samples_leaf=18,random_state=cfg["seed"]).fit(x,y)
            for name,x in (("coordinate_direct",x1),("observable_direct",x2))}
        result[horizon]["prior"] = float(np.mean(y))
        result[horizon]["train_windows"] = len(y)
    return result


def main():
    cohort,cfg,root,digest = protocol()
    torch.set_num_threads(2)
    folder = Path("runs/mdcath_instability")
    folder.mkdir(parents=True,exist_ok=True)
    begin = time.perf_counter()
    print("loading frozen training traces",flush=True)
    train = load_dataset(root,cohort["train"],cfg["temperatures"],cfg["train_replicas"],cfg["frames"],cfg["groups"])
    print("fitting",len(train),"replicas",flush=True)
    results = {"code_commit": subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
               "registry_sha256":digest,"traces":len(train),"config":cfg,"data_seconds":time.perf_counter()-begin,
               "fits":{}}
    small = {r["system"] for r in cohort["train"][:64]}
    for seed in SEEDS:
        for mode in MODES if seed==SEEDS[0] else ("conditioned",):
            begin = time.perf_counter()
            subjects = [x for x in train if x.name in small] if mode=="small" else train
            model,history = train_model(mode,subjects,cfg,seed)
            path = folder/f"{mode}_{seed}.pt"
            torch.save(model.state_dict(),path)
            results["fits"][path.stem] = {"seconds":time.perf_counter()-begin,"loss":history,
                                         "sha256":sha256(path.read_bytes()).hexdigest(),"traces":len(subjects)}
            dump(folder/"fit.json",results)
    begin = time.perf_counter()
    baselines = fit_baselines(train,cfg)
    joblib.dump(baselines,folder/"direct.joblib",compress=3)
    results["direct_hash"] = sha256((folder/"direct.joblib").read_bytes()).hexdigest()
    results["direct_fit_seconds"] = time.perf_counter()-begin
    dump(folder/"fit.json",results)


if __name__=="__main__":
    main()
