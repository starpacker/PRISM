"""Development-only second candidate: atom identity/reference, latent dynamics and subset utility."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import multiprocessing as mp
import subprocess
import time

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from scripts import run_atom_alignment as ex
from prism.data import md_group, mdcath_pdb_records

RICH = ex.ART / "rich"
STATIC = {}
STEPS = (2, 8, 16)
UPDATES = 1800


def static_metadata(rows):
    for tr,*_ in rows:
        if tr.protein in STATIC:
            continue
        with h5py.File(ex.ROOT / f"mdcath_dataset_{tr.protein}.h5","r") as f:
            records=mdcath_pdb_records(md_group(f))
        names=[int.from_bytes(hashlib.blake2b(r[12:16].strip().encode(),digest_size=2).digest(),"little")%251+1 for r in records]
        ref=np.asarray([[r[i:i+8] for i in (30,38,46)] for r in records],dtype=np.float32)*.1
        if len(ref)!=len(tr.elem):
            raise ValueError("Reference and trajectory topology differ")
        STATIC[tr.protein]=ref,np.array(names,np.int64)


def extras(rows,device):
    static_metadata(rows)
    n=max(len(tr.elem) for tr,*_ in rows)
    reference=np.zeros((len(rows),n,3),np.float32)
    names=np.zeros((len(rows),n),np.int64)
    for b,(tr,*_) in enumerate(rows):
        reference[b,:len(tr.elem)],names[b,:len(tr.elem)]=STATIC[tr.protein]
    return dict(reference=torch.from_numpy(reference).to(device),names=torch.from_numpy(names).to(device))


def future_targets(part,device):
    n=max(len(tr.elem) for tr,*_ in part)
    vals=np.zeros((len(part),len(STEPS),n,3),np.float32)
    for b,(tr,_,t,_) in enumerate(part):
        vals[b,:,:len(tr.elem)]=tr.xyz[[t+s for s in STEPS]]
    return torch.from_numpy(vals).to(device)


def fit(rank, rows, dev):
    from prism.atom_rich import AtomRichModel
    from prism.atom_utility import utility_ranking_loss
    torch.set_num_threads(1)
    seed=ex.CFG["seeds"][rank]
    device=torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    groups=ex.training_set_index(rows)
    mu,sd=ex.normalization(rows)
    mean,scale=[torch.tensor(a,device=device) for a in (mu,sd)]
    for mode in ex.CFG["modes"]:
        start=time.monotonic()
        rng=np.random.default_rng(seed)
        torch.manual_seed(seed)
        net=AtomRichModel(mode=mode).to(device)
        opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.0002)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,UPDATES,eta_min=.00015)
        history,checks=[],[]
        best=np.inf
        for step in range(1,UPDATES+1):
            net.train()
            part=[rows[rng.choice(groups[t])] for t in rng.integers(10,size=ex.CFG["batch_size"])]
            x=ex.batch(part,device)
            meta=extras(part,device)
            task=x[4]
            is_cont=torch.isin(task,task.new_tensor(ex.CONT))
            y=mean.new_tensor([r[3] for r in part])
            truth=(y-mean[task])/scale[task]
            p,idx,_=net(*x,**meta,horizon=16,draws=3,exploration=max(0.,1-step/(.55*UPDATES)))
            energy=(p-truth[:,None]).abs().mean(1)-.5*(p-p.roll(1,1)).abs().mean(1)
            event=F.binary_cross_entropy_with_logits(p,y[:,None].expand_as(p),reduction="none").mean(1)
            loss=torch.where(is_cont,energy+.08*(p.mean(1)-truth).square(),event).mean()
            if step%4==0:
                dyn=net.latent_forecast_loss(x,future_targets(part,device),STEPS,**meta,index=idx,draws=2)
                loss=loss+.1*dyn
            if step>200 and step%5==0 and mode in ("aligned","markov"):
                loss=loss+.08*utility_ranking_loss(net,x,truth,**meta,horizon=16,draws=2)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite rich fit {seed} {mode} {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
            sched.step()
            history.append(float(loss.detach()))
            if step in (600,1200,1800):
                with torch.random.fork_rng(devices=[device.index] if device.type=="cuda" else []):
                    torch.manual_seed(seed+884)
                    scores=ex.predict(net,dev,device,mean,scale,8,"validation",rich=True)[0]
                by=defaultdict(list)
                for (_,q,_,_),s in zip(dev,scores,strict=True):
                    by[q.task].append(s/sd[q.task])
                val=float(np.mean([np.mean(v) for v in by.values()]))
                checks.append(dict(step=step,validation=val,task={k:float(np.mean(v)) for k,v in by.items()}))
                path=RICH/f"{mode}_{seed}.pt"
                if val<best:
                    best=val
                    torch.save(dict(model=net.state_dict(),mean=mean.cpu(),scale=scale.cpu(),step=step),path)
                print("rich",mode,seed,step,round(val,5),flush=True)
        ex.save(RICH/f"{mode}_{seed}.json",dict(mode=mode,seed=seed,updates=UPDATES,checks=checks,losses=history,
                seconds=time.monotonic()-start,sha256=ex.sha(path),device=str(device),
                params=sum(p.numel() for p in net.parameters())))


def train():
    start=time.monotonic()
    RICH.mkdir(exist_ok=True)
    rows=ex.cases(ex.read("train",ex.CFG["train_replicas"]),True)
    dev=ex.cases(ex.read("validation",[ex.CFG["validation_replica"]]))
    rng=np.random.default_rng(9602)
    dev=[dev[j] for i in ex.training_set_index(dev) for j in rng.choice(i,min(36,len(i)),replace=False)]
    static_metadata(rows)
    static_metadata(dev)
    ex.save(RICH/"cohort.json",dict(load_seconds=time.monotonic()-start,cases=len(rows),validation=len(dev),
            code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),split=ex.sha(ex.MANIFEST)))
    ctx=mp.get_context("fork")
    jobs=[ctx.Process(target=fit,args=(i,rows,dev)) for i in range(2)]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join()
    if any(job.exitcode for job in jobs):
        raise RuntimeError(f"Rich fits failed: {[j.exitcode for j in jobs]}")


def select():
    choices={}
    for mode in ex.CFG["modes"]:
        values={}
        for family,folder in (("original",ex.ART),("rich",RICH)):
            scores=[]
            for seed in ex.CFG["seeds"]:
                spec=json.loads((folder/f"{mode}_{seed}.json").read_text())
                if spec["sha256"]!=ex.sha(folder/f"{mode}_{seed}.pt"):
                    raise ValueError("Fit/checkpoint mismatch")
                scores.append(min(c["validation"] for c in spec["checks"]))
            values[family]=float(np.mean(scores))
        choices[mode]=dict(chosen=min(values,key=values.get),validation=values)
    ex.save(ex.ART/"selection.json",choices)
    locks={str(p.relative_to(ex.ART)):ex.sha(p) for p in [*ex.ART.glob("*.pt"),*RICH.glob("*.pt"),
             ex.ART/"baselines.joblib",ex.ART/"selection.json"]}
    ex.save(ex.ART/"frozen.json",locks)
    print(choices,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("train","select"))
    args=parser.parse_args()
    (train if args.stage=="train" else select)()
