"""Train or evaluate the frozen raw-atom experiment. Run as a module from the worktree."""
import argparse
import csv
import gzip
import hashlib
import json
import multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import time
import tomllib

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

RESULT = Path("results/atom_alignment")
ART = Path("artifacts/atom_alignment")
CONT = (0, 1, 2, 4)
CFG = tomllib.loads(Path("configs/atom_alignment.toml").read_text())
MANIFEST = Path("data/splits/atom_alignment.json")
REG = json.loads(MANIFEST.read_bytes())
ROOT = Path(tomllib.loads(Path("configs/local.toml").read_text())["paths"]["mdcath"])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read(fold, reps):
    from prism.atom_data import load_traces
    def one(row):
        return list(load_traces(ROOT, [row], CFG["temperatures"], reps, CFG["frames"]))
    with ThreadPoolExecutor(max_workers=4) as pool:
        return [tr for pack in pool.map(one, REG["folds"][fold]) for tr in pack]


def cases(traces, train=False, protocol="seen"):
    from prism.atom_data import targets
    out = []
    for tr in traces:
        starts = range(2, len(tr.xyz)-16, CFG["train_stride"]) if train else CFG["eval_starts"]
        for q in tr.queries:
            comp = getattr(q, "composition_holdout", False)
            group = "composition" if comp else ("query" if q.heldout else "seen")
            if group != protocol:
                continue
            for t in starts:
                if t + CFG["horizon_ns"] >= len(tr.xyz):
                    continue
                eligible, y = targets(tr, q, t, CFG["horizon_ns"])
                if eligible:
                    out.append((tr,q,t,float(y)))
    return out


def batch(rows, device):
    b = len(rows)
    n = max(len(tr.elem) for tr, *_ in rows)
    xyz = np.zeros((b,3,n,3),np.float32)
    elem = np.full((b,n),-1,np.int64)
    resid = np.full_like(elem,-1)
    role = np.zeros_like(elem)
    for i,(tr,q,t,_) in enumerate(rows):
        m = len(tr.elem)
        xyz[i,:,:m] = tr.xyz[t-2:t+1]
        elem[i,:m],resid[i,:m],role[i,:m] = tr.elem,tr.resid,q.mask
    task = np.array([q.task for _,q,_,_ in rows],dtype=np.int64)
    temp = np.array([tr.temp for tr,*_ in rows],dtype=np.float32)
    return tuple(torch.from_numpy(v).to(device) for v in (xyz,elem,resid,role,task,temp))


def score(samples,y,task):
    sorted_x = np.sort(samples,axis=1)
    n = samples.shape[1]
    spread = (sorted_x * (2*np.arange(n)+1-n)).sum(1) / n**2
    crps = np.abs(samples-y[:,None]).mean(1)-spread
    return np.where(np.isin(task,CONT),crps,(samples.mean(1)-y)**2)


def normalization(rows):
    vals = defaultdict(list)
    for _,q,_,y in rows:
        vals[q.task].append(y)
    mean = np.zeros(10,np.float32)
    scale = np.ones(10,np.float32)
    for t in CONT:
        mean[t],scale[t] = np.mean(vals[t]),max(np.std(vals[t]),1e-4)
    if set(vals) != set(range(10)):
        raise RuntimeError(f"Missing training tasks: {set(range(10))-set(vals)}")
    return mean,scale


def decode(pred, task, mean, scale):
    is_cont = torch.isin(task,task.new_tensor(CONT))
    return torch.where(is_cont[:,None],pred*scale[task,None]+mean[task,None],pred.sigmoid())


def args_for_intervention(name, rows, inputs, device):
    if name == "swapped":
        # Change only router instruction. Prefer same operator on a different region.
        other = [next((p for p in tr.queries if p.task==q.task and p.key!=q.key),
                      next(p for p in tr.queries if p.task!=q.task)) for tr,q,_,_ in rows]
        role = np.zeros(tuple(inputs[3].shape), dtype=np.int64)
        for i,q in enumerate(other):
            role[i,:len(q.mask)] = q.mask
        return dict(route_task=inputs[4].new_tensor([q.task for q in other]),route_role=torch.from_numpy(role).to(device))
    if name in ("replace","slot0"):
        return dict(intervention="remove_distal" if name=="replace" else "remove_slot")
    return {}


@torch.no_grad()
def predict(model, rows, device, mean, scale, draws, method, *, rich=False):
    from scripts.refine_atom_alignment import extras
    all_scores, all_means, indices = [], [], []
    model.eval()
    for p in range(0,len(rows),CFG["batch_size"]):
        part = rows[p:p+CFG["batch_size"]]
        inputs = batch(part,device)
        meta=extras(part,device) if rich else {}
        options=args_for_intervention(method,part,inputs,device)
        if method=="snapshot":
            still=(inputs[0][:,-1:].expand_as(inputs[0]),*inputs[1:])
            with torch.random.fork_rng(devices=[device.index or 0] if device.type=="cuda" else []):
                _,fixed,_=model(*still,**meta,horizon=1,draws=1)
            options=dict(intervention=fixed)
        pred, idx, _ = model(*inputs, horizon=CFG["horizon_ns"], draws=draws, **options, **meta)
        sample = decode(pred,inputs[4],mean,scale).cpu().numpy()
        all_scores.extend(score(sample,np.array([r[3] for r in part]),inputs[4].cpu().numpy()))
        all_means.extend(sample.mean(1))
        if method == "aligned":
            indices.extend(idx.cpu().numpy())
    return all_scores,all_means,indices


def training_set_index(rows):
    return [np.array([i for i,(_,q,_,_) in enumerate(rows) if q.task==t]) for t in range(10)]


def train_one(mode, seed, rows, indexes, dev, device):
    from prism.atom_model import AtomModel
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mu,sd = normalization(rows)
    mean,scale = [torch.tensor(v,device=device) for v in (mu,sd)]
    model = AtomModel(mode=mode).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,CFG["updates"],eta_min=.0002)
    losses,checks = [],[]
    best = np.inf
    begin = time.monotonic()
    for step in range(1, CFG["updates"]+1):
        model.train()
        part = [rows[rng.choice(indexes[t])] for t in rng.integers(10,size=CFG["batch_size"])]
        x = batch(part,device)
        y = mean.new_tensor([r[3] for r in part])
        t = x[4]
        pred,_,_ = model(*x, horizon=16, draws=3, exploration=max(0.,1-step/(.6*CFG["updates"])))
        truth = (y-mean[t])/scale[t]
        proper = (pred-truth[:,None]).abs().mean(1) - .5*(pred-pred.roll(1,1)).abs().mean(1)
        bce = F.binary_cross_entropy_with_logits(pred, y[:,None].expand_as(pred),reduction="none").mean(1)
        loss = torch.where(torch.isin(t,t.new_tensor(CONT)),proper+.08*(pred.mean(1)-truth).square(),bce).mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite training loss {mode} {seed} {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
        if step in CFG["checkpoints"]:
            with torch.random.fork_rng(devices=[device.index] if device.type=="cuda" else []):
                torch.manual_seed(seed+884)
                scores = predict(model,dev,device,mean,scale,8,"validation")[0]
            group = defaultdict(list)
            for (_,q,_,_),v in zip(dev,scores,strict=True):
                group[q.task].append(v / sd[q.task])
            metric = float(np.mean([np.mean(v) for v in group.values()]))
            checks.append(dict(step=step,validation=metric,task={k:float(np.mean(v)) for k,v in group.items()}))
            if metric < best:
                best = metric
                torch.save(dict(model=model.state_dict(),mean=mean.cpu(),scale=scale.cpu(),step=step),ART/f"{mode}_{seed}.pt")
            print(mode,seed,step,round(metric,5),flush=True)
    out = ART/f"{mode}_{seed}.pt"
    save(ART/f"{mode}_{seed}.json",dict(seed=seed,mode=mode,seconds=time.monotonic()-begin,updates=len(losses),
         losses=losses,checks=checks,sha256=sha(out),device=str(device),params=sum(p.numel() for p in model.parameters())))


def neural_worker(rank,rows,dev):
    torch.set_num_threads(1)
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    indexes = training_set_index(rows)
    for mode in CFG["modes"]:
        train_one(mode,CFG["seeds"][rank],rows,indexes,dev,device)


def obs_feature(row):
    tr,q,t,_ = row
    hist = q.y[t-2:t+1]
    components = getattr(q,"components",None)
    aux = components[t-2:t+1].reshape(-1) if q.task==8 and components is not None else np.zeros(6)
    return np.r_[tr.temp,t,len(tr.residue_labels),hist,np.diff(hist),aux]


def direct_feature(row):
    tr,q,t,_ = row
    # Rigid-motion invariant summaries are used solely by the external tree control.
    x = tr.xyz[t-2:t+1]
    ctr = x.mean(1)
    features = [tr.temp,t,len(tr.residue_labels)]
    for mask in (q.mask==1,q.mask==2):
        if mask.any():
            a = x[:,mask].mean(1)
            rad = np.sqrt(np.square(x[:,mask]-a[:,None]).sum(2).mean(1))
        else:
            a, rad = ctr, np.zeros(3)
        features.extend(np.r_[rad,np.linalg.norm(a-ctr,axis=1)])
    features.extend(np.sqrt(np.square(x-ctr[:,None]).sum(2).mean(1)))
    if (q.mask==1).any() and (q.mask==2).any():
        features.extend(np.linalg.norm(x[:,q.mask==1].mean(1)-x[:,q.mask==2].mean(1),axis=1))
    else:
        features.extend([0.]*3)
    return features


def fit_baselines(rows):
    start=time.monotonic()
    models = {}
    for method,fn in (("observable",obs_feature),("direct",direct_feature)):
        for t,index in enumerate(training_set_index(rows)):
            rng = np.random.default_rng(711+t)
            chosen = rng.choice(index,min(12000,len(index)),replace=False)
            x = np.asarray([fn(rows[i]) for i in chosen])
            y = np.array([rows[i][3] for i in chosen])
            opts = dict(max_iter=90,max_leaf_nodes=15,l2_regularization=2.,random_state=97,
                        early_stopping=False)
            if t in CONT:
                fits = [HistGradientBoostingRegressor(loss="quantile",quantile=a,**opts).fit(x,y)
                        for a in (np.arange(8)+.5)/8]
            elif len(np.unique(y))==1:
                fits = float(y[0])
            else:
                fits = HistGradientBoostingClassifier(**opts).fit(x,y)
            models[method,t] = fits
    joblib.dump(models,ART/"baselines.joblib",compress=3)
    save(ART/"baselines.json",dict(seconds=time.monotonic()-start,sha256=sha(ART/"baselines.joblib")))


def baseline_predict(rows, models, method):
    out = np.empty((len(rows),8))
    for t,index in enumerate(training_set_index(rows)):
        if not len(index):
            continue
        if method=="persistence":
            for i in index:
                _,q,end,_ = rows[i]
                out[i,:] = q.y[end] if t in CONT else 0.
        else:
            fn = obs_feature if method=="observable" else direct_feature
            x = np.asarray([fn(rows[i]) for i in index])
            fit = models[method,t]
            if isinstance(fit,list):
                out[index] = np.column_stack([est.predict(x) for est in fit])
            elif isinstance(fit,float):
                out[index] = fit
            else:
                out[index] = fit.predict_proba(x)[:,1,None]
    return score(out,np.array([r[3] for r in rows]),np.array([r[1].task for r in rows])),out.mean(1)


def coverage(rows):
    return {t:dict(n=len(i),positive=int(sum(rows[j][3] for j in i)) if t not in CONT else None)
            for t,i in enumerate(training_set_index(rows))}


def train():
    start=time.monotonic()
    tr=read("train",CFG["train_replicas"])
    rows=cases(tr,True)
    dev=cases(read("validation",[CFG["validation_replica"]]))
    rng=np.random.default_rng(9602)
    dev=[dev[j] for i in training_set_index(dev) for j in rng.choice(i,min(36,len(i)),replace=False)]
    save(ART/"cohort.json",dict(train_traces=len(tr),train_cases=coverage(rows),validation=coverage(dev),
         load_seconds=time.monotonic()-start,split_sha=sha(MANIFEST),
         code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    ctx=mp.get_context("fork")
    jobs=[ctx.Process(target=neural_worker,args=(j,rows,dev)) for j in range(2)]
    jobs.append(ctx.Process(target=fit_baselines,args=(rows,)))
    for job in jobs:
        job.start()
    for job in jobs:
        job.join()
    if any(job.exitcode for job in jobs):
        raise RuntimeError(f"Fit failed: {[j.exitcode for j in jobs]}")
    files=list(ART.glob("*_*.pt"))+[ART/"baselines.joblib"]
    save(ART/"frozen.json",{p.name:sha(p) for p in files})


def evaluate():
    from prism.atom_model import AtomModel
    from scripts.refine_atom_alignment import RICH, static_metadata
    from prism.atom_rich import AtomRichModel
    choices=json.loads((ART/"selection.json").read_text())
    lock=json.loads((ART/"frozen.json").read_text())
    for name,digest in lock.items():
        if sha(ART/name)!=digest:
            raise RuntimeError(f"Changed fit: {name}")
    models=joblib.load(ART/"baselines.joblib")
    device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    fields="fold protein cluster replica temp time task query seed method score target prediction".split()
    clusters={r["system"]:r["cluster"] for f in REG["folds"].values() for r in f}
    audit,costs,counts=[],{},{}
    with gzip.open(RESULT/"scores.tmp.gz","wt") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for fold,source,rep,kind in [
            ("replica","replica",4,"seen"),("unseen_query","replica",3,"query"),
            ("unseen_composition","replica",3,"composition"),("unseen_protein","unseen_protein",4,"seen")]:
            traces=read(source,[rep])
            rows=cases(traces,protocol=kind)
            static_metadata(rows)
            counts[fold]=coverage(rows)
            print(fold,len(rows),flush=True)
            if not rows:
                continue
            def write(seed,method,scores,means):
                for (tr,q,t,y),s,m in zip(rows,scores,means,strict=True):
                    writer.writerow(dict(zip(fields,(fold,tr.protein,clusters[tr.protein],tr.replica,tr.temp,
                                         t,q.task,q.key,seed,method,s,y,m),strict=True)))
            for method in ("persistence","observable","direct"):
                print(fold,method,flush=True)
                start=time.monotonic()
                scores,means=baseline_predict(rows,models,method)
                for seed in CFG["seeds"]:
                    write(seed,method,scores,means)
                f.flush()
                costs[fold+"."+method]=time.monotonic()-start
            for seed in CFG["seeds"]:
                for mode in CFG["modes"]:
                    rich=choices[mode]["chosen"]=="rich"
                    folder=RICH if rich else ART
                    state=torch.load(folder/f"{mode}_{seed}.pt",map_location=device,weights_only=True)
                    net=(AtomRichModel if rich else AtomModel)(mode=mode).to(device)
                    net.load_state_dict(state["model"])
                    methods=[mode,"swapped","replace","slot0","snapshot"] if mode=="aligned" else [mode]
                    for method in methods:
                        print(fold,seed,method,flush=True)
                        start=time.monotonic()
                        torch.manual_seed(seed+765)
                        scores,means,idx=predict(net,rows,device,state["mean"],state["scale"],CFG["draws"],method,rich=rich)
                        write(seed,method,scores,means)
                        costs[f"{fold}.{seed}.{method}"]=time.monotonic()-start
                        if method=="aligned":
                            for (tr,q,t,_),ix in zip(rows,idx,strict=True):
                                if tr.temp==413 and t==2 and seed==CFG["seeds"][0] and fold=="unseen_protein":
                                    audit.append(dict(protein=tr.protein,task=q.task,query=q.key,
                                        slots=[[str(tr.atom_labels[i]) for i in slot if i>=0] for slot in ix],
                                        indices=ix.tolist(),role=q.mask[ix].tolist()))
    (RESULT/"scores.tmp.gz").replace(RESULT/"scores.csv.gz")
    save(RESULT/"support.json",audit)
    save(RESULT/"evaluation.json",dict(counts=counts,seconds=costs,draws=CFG["draws"],split=sha(MANIFEST)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("train","evaluate"))
    args=parser.parse_args()
    if sha(Path("configs/atom_alignment.toml")) != REG["config_sha"]:
        raise RuntimeError("Frozen configuration mismatch")
    ART.mkdir(parents=True,exist_ok=True)
    RESULT.mkdir(parents=True,exist_ok=True)
    (train if args.stage=="train" else evaluate)()
