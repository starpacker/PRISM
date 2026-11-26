"""Supplementary three-frame all-atom direct neural forecast, without propagation."""

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from prism.atom_data import TASKS
from prism.atom_model import TASK_EXPRESSIONS
from prism.atom_rich import ReferenceGeometry
from scripts import run_atom_alignment as ex
from scripts.analyze_atom_alignment import bootstrap_ci
from scripts.refine_atom_alignment import UPDATES, extras, static_metadata


ART = ex.ART / "direct_nn"
RESULT = ex.RESULT / "direct_nn"
QUANTILES = 24
CHECKPOINTS = (600,1200,1800)
KEY = ("fold","cluster","protein","replica","temp","time","task","query","seed")
FOLDS = (("replica","replica",4,"seen"),("unseen_query","replica",3,"query"),
         ("unseen_composition","replica",3,"composition"),("unseen_protein","unseen_protein",4,"seen"))


class DirectAtomNN(nn.Module):
    """All atoms enter each observed-frame encoder. The head reads all three codes."""
    def __init__(self):
        super().__init__()
        self.encoder = ReferenceGeometry(32,4)
        vocab = sorted({word for expr in TASK_EXPRESSIONS for word in expr})
        self.register_buffer("tokens",torch.tensor([[vocab.index(word) for word in expr]
                                                   for expr in TASK_EXPRESSIONS]))
        self.words = nn.Embedding(len(vocab),32)
        self.head = nn.Sequential(nn.Linear(24+16+32+1,64),nn.SiLU(),nn.Linear(64,10*QUANTILES))

    def forward(self,xyz,elem,resid,role,task,temp,*,names,reference):
        if xyz.ndim != 4 or xyz.shape[1]!=3 or xyz.shape[-1]!=3:
            raise ValueError("expected exactly three raw atom frames")
        ids = torch.arange(elem.shape[1],device=elem.device).expand_as(elem).masked_fill(elem<0,-1)
        history = self.encoder(xyz,elem,resid,role,ids[:,None],None,reference,names,wide=True)
        prompt = self.words(self.tokens[task]).sum(1)/np.sqrt(3.)
        summary = torch.cat([history.flatten(1),history.diff(dim=1).flatten(1),prompt,
                             (temp[:,None]-400.)/100.],-1)
        raw = self.head(summary).reshape(len(elem),10,QUANTILES)
        selected = raw[torch.arange(len(elem),device=elem.device),task]
        location = selected[:,:1]
        gaps = F.softplus(selected[:,1:]) * (3./QUANTILES)
        offsets = F.pad(gaps.cumsum(-1),(1,0))
        quantile = location + offsets - offsets.mean(-1,keepdim=True)
        return torch.where(((task<=2)|(task==4))[:,None],quantile,location)


def training_loss(pred,y,task,mean,scale):
    truth = (y-mean[task])/scale[task]
    rank = (torch.arange(QUANTILES,device=y.device,dtype=y.dtype)+.5)/QUANTILES
    residual = truth[:,None] - pred
    pinball = 2*torch.maximum(rank*residual,(rank-1)*residual).mean(-1)
    smooth = .08*(pred.mean(-1)-truth).square()
    binary = F.binary_cross_entropy_with_logits(pred[:,0],y,reduction="none")
    return torch.where((task<=2)|(task==4),pinball+smooth,binary).mean()


@torch.inference_mode()
def predict(net,rows,device,mean,scale,validation=False):
    net.eval()
    scores,means = [],[]
    for i in range(0,len(rows),ex.CFG["batch_size"]):
        part = rows[i:i+ex.CFG["batch_size"]]
        inputs = ex.batch(part,device)
        output = net(*inputs,**extras(part,device))
        if validation:
            output = output[:,1::3]  # 8 exact quantile midpoint locations.
        sample = ex.decode(output,inputs[4],mean,scale).cpu().numpy()
        ys = np.array([r[3] for r in part])
        scores.extend(ex.score(sample,ys,inputs[4].cpu().numpy()))
        means.extend(sample.mean(1))
    return scores,means


def fit(rank,rows,dev):
    seed = ex.CFG["seeds"][rank]
    torch.set_num_threads(1)
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    start = time.monotonic()
    groups = ex.training_set_index(rows)
    mu,sd = ex.normalization(rows)
    mean,scale = [torch.tensor(a,device=device) for a in (mu,sd)]
    net = DirectAtomNN().to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.0002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,UPDATES,eta_min=.00015)
    best = np.inf
    losses,checks = [],[]
    path = ART/f"direct_nn_{seed}.pt"
    for step in range(1,UPDATES+1):
        net.train()
        part = [rows[rng.choice(groups[t])] for t in rng.integers(10,size=ex.CFG["batch_size"])]
        inputs = ex.batch(part,device)
        y = mean.new_tensor([r[3] for r in part])
        loss = training_loss(net(*inputs,**extras(part,device)),y,inputs[4],mean,scale)
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss at step {step}, seed {seed}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
        if step in CHECKPOINTS:
            scores,_ = predict(net,dev,device,mean,scale,validation=True)
            groups_val = defaultdict(list)
            for (_,q,_,_),v in zip(dev,scores,strict=True):
                groups_val[q.task].append(v/sd[q.task])
            by_task = {k:float(np.mean(v)) for k,v in groups_val.items()}
            val = float(np.mean(list(by_task.values())))
            checks.append(dict(step=step,validation=val,task=by_task))
            if val < best:
                best=val
                torch.save(dict(model=net.state_dict(),mean=mean.cpu(),scale=scale.cpu(),step=step),path)
            print("direct_nn",seed,step,round(val,6),flush=True)
    ex.save(ART/f"direct_nn_{seed}.json",dict(seed=seed,updates=UPDATES,losses=losses,checks=checks,
            parameters=sum(p.numel() for p in net.parameters()),seconds=time.monotonic()-start,
            device=str(device),max_allocated_bytes=(torch.cuda.max_memory_allocated(device)
                                                    if device.type=="cuda" else None),sha256=ex.sha(path)))


def case_digest(rows):
    h = hashlib.sha256()
    for tr,q,t,y in rows:
        h.update(f"{tr.protein}\t{tr.replica}\t{tr.temp}\t{q.task}\t{q.key}\t{t}\t{y:.12g}\n".encode())
    return h.hexdigest()


def train():
    if (ART/"frozen.json").exists():
        raise RuntimeError("Direct baseline already frozen")
    start=time.monotonic()
    ART.mkdir(parents=True,exist_ok=True)
    rows=ex.cases(ex.read("train",ex.CFG["train_replicas"]),True)
    dev=ex.cases(ex.read("validation",[ex.CFG["validation_replica"]]))
    rng=np.random.default_rng(9602)
    dev=[dev[j] for i in ex.training_set_index(dev) for j in rng.choice(i,min(36,len(i)),replace=False)]
    static_metadata(rows)
    static_metadata(dev)
    sha=ex.sha(ex.MANIFEST)
    ex.save(ART/"cohort.json",dict(train_cases=ex.coverage(rows),validation_cases=ex.coverage(dev),
            ordered_train_sha256=case_digest(rows),ordered_validation_sha256=case_digest(dev),
            load_seconds=time.monotonic()-start,split_sha256=sha,updates=UPDATES,checkpoints=CHECKPOINTS,
            seeds=ex.CFG["seeds"],batch_size=ex.CFG["batch_size"],horizon_ns=16,quantiles=QUANTILES,
            optimizer="AdamW lr=.0015 decay=.0002; cosine to .00015; clip=2",
            code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    children=[mp.get_context("fork").Process(target=fit,args=(rank,rows,dev)) for rank in range(2)]
    for child in children:
        child.start()
    for child in children:
        child.join()
    if any(c.exitcode for c in children):
        raise RuntimeError(f"Direct fits failed {[c.exitcode for c in children]}")
    lock={p.name:ex.sha(p) for p in sorted(ART.glob("direct_nn_*"))}
    lock["cohort.json"]=ex.sha(ART/"cohort.json")
    ex.save(ART/"frozen.json",lock)


def paired_summary(rows,seed):
    """Average seeds within matched cases, starts/queries within proteins, then clusters."""
    by_case=defaultdict(list)
    for r in rows:
        key=tuple(r[k] for k in KEY if k!="seed")
        by_case[key].append(r)
    by_protein=defaultdict(list)
    events=0
    for records in by_case.values():
        r=records[0]
        by_protein[r["cluster"],r["protein"]].append(np.mean(
            [[v["direct"],v["aligned"]] for v in records],axis=0))
        events += int(str(r["task"]) not in ("0","1","2","4") and r["target"]==1)
    by_cluster=defaultdict(list)
    for (cluster,_),v in by_protein.items():
        by_cluster[cluster].append(np.mean(v,axis=0))
    result=dict(cases=len(by_case),paired_rows=len(rows),proteins=len(by_protein),
                clusters=len(by_cluster),events=(events if rows and str(rows[0]["task"]) in
                ("3","5","6","7","8","9") else None),direct=None,aligned=None,gain=None,gain_ci95=None)
    if by_cluster:
        cluster=np.stack([np.mean(by_cluster[c],axis=0) for c in sorted(by_cluster)])
        difference=cluster[:,0]-cluster[:,1]
        result.update(direct=float(cluster[:,0].mean()),aligned=float(cluster[:,1].mean()),
                      gain=float(difference.mean()),gain_ci95=(bootstrap_ci(difference,seed)
                      if len(difference)>1 else None))
    return result


def evaluate(device):
    from scripts.interpret_atom_alignment import read_completed
    _,reg=read_completed(ex.ART,ex.RESULT,ex.MANIFEST)
    primary=ex.RESULT/"scores.csv.gz"
    if not primary.is_file():
        raise RuntimeError("Primary evaluation must complete before direct baseline scoring")
    lock=json.loads((ART/"frozen.json").read_text())
    if any(ex.sha(ART/f)!=v for f,v in lock.items()):
        raise ValueError("Direct baseline lock differs from its fitted artifacts")
    if json.loads((ART/"cohort.json").read_text())["split_sha256"]!=ex.sha(ex.MANIFEST):
        raise ValueError("Direct and primary fits used different registrations")
    RESULTS_FIELDS=(*KEY,"target","prediction","score","aligned_score")
    RESULT.mkdir(parents=True,exist_ok=True)
    primary_lookup={}
    with gzip.open(primary,"rt") as stream:
        for r in csv.DictReader(stream):
            if r["method"]=="aligned":
                key=tuple(r[k] for k in KEY)
                if key in primary_lookup:
                    raise ValueError(f"Duplicate primary key {key}")
                primary_lookup[key]=(float(r["target"]),float(r["score"]))
    models={}
    for seed in ex.CFG["seeds"]:
        state=torch.load(ART/f"direct_nn_{seed}.pt",map_location=device,weights_only=True)
        net=DirectAtomNN().to(device)
        net.load_state_dict(state["model"])
        models[seed]=(net,state["mean"],state["scale"])
    groups=defaultdict(list)
    costs={}
    clusters={r["system"]:r["cluster"] for v in reg["folds"].values() for r in v}
    raw=RESULT/"scores.csv.gz"
    pending=RESULT/"scores.tmp.gz"
    torch.set_num_threads(2)
    with gzip.open(pending,"wt",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=RESULTS_FIELDS)
        writer.writeheader()
        for fold,source,rep,kind in FOLDS:
            rows=ex.cases(ex.read(source,[rep]),protocol=kind)
            static_metadata(rows)
            for seed,(net,mean,scale) in models.items():
                start=time.monotonic()
                scored,predicted=predict(net,rows,device,mean,scale)
                costs[f"{fold}.{seed}"]=time.monotonic()-start
                for (tr,q,t,y),score,pred in zip(rows,scored,predicted,strict=True):
                    r=dict(fold=fold,cluster=clusters[tr.protein],protein=tr.protein,replica=rep,temp=tr.temp,
                           time=t,task=q.task,query=q.key,seed=seed)
                    key=tuple(str(r[k]) for k in KEY)
                    target,aligned=primary_lookup.pop(key)
                    if not np.isclose(target,y,atol=1e-10,rtol=1e-10) or not np.isfinite([score,aligned,pred]).all():
                        raise ValueError(f"Invalid paired row {key}")
                    writer.writerow(dict(**r,target=y,prediction=pred,score=score,aligned_score=aligned))
                    groups[fold,q.task].append(dict(**r,target=y,direct=score,aligned=aligned))
            print("direct_nn evaluated",fold,len(rows),flush=True)
    if primary_lookup:
        raise ValueError(f"Missing {len(primary_lookup)} aligned pairs")
    pending.replace(raw)
    summary={}
    table=RESULT/"per_task.csv"
    with table.open("w",newline="") as stream:
        cols="fold task name cases paired_rows proteins clusters events direct aligned gain ci_low ci_high".split()
        writer=csv.DictWriter(stream,fieldnames=cols)
        writer.writeheader()
        for ix,(fold,*_) in enumerate(FOLDS):
            summary[fold]={}
            for task in range(10):
                result=paired_summary(groups[fold,task],20261126+100*ix+task)
                summary[fold][task]=result
                low,high=result["gain_ci95"] or (None,None)
                writer.writerow(dict(fold=fold,task=task,name=TASKS[task],ci_low=low,ci_high=high,
                                     **{k:v for k,v in result.items() if k!="gain_ci95"}))
    ex.save(RESULT/"report.json",dict(method="Direct all-atom reference/name/role model with 24 conditional midpoint quantiles; binary sigmoid. Three observed frame encodings feed a nonlinear head, without a rollout.",
         evaluation="Supplementary paired differences, outside the locked 60 primary comparisons. Positive gain favors the aligned rollout; mean difference direct minus aligned, 95% bootstrap CI over equal-weight sequence clusters. Seeds and windows are paired within proteins.",
         seeds=ex.CFG["seeds"],timing_seconds=costs,raw_sha256=ex.sha(raw),table_sha256=ex.sha(table),
         primary_sha256=ex.sha(primary),checkpoint_lock_sha256=ex.sha(ART/"frozen.json"),folds=summary))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("train","evaluate"))
    parser.add_argument("--device",default=None)
    args=parser.parse_args()
    if args.stage=="train":
        train()
    else:
        evaluate(torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")))
