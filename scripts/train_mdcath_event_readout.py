"""Validation-driven first-passage correction with the final domains unopened."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from prism.instability_data import load_dataset
from prism.instability_model import RiskModel, perturb_projection
from scripts.audit_data import dump
from scripts.train_mdcath_instability import protocol


ARM_SCHEDULE = (
    ("risk_conditioned",26112706,160), ("risk_conditioned",26112707,160),
    ("risk_universal",26112706,160), ("risk_small",26112706,64),
)


def draw_batch(dataset,cfg,steps,rng):
    data, statics, temp, tasks, labels, starts = [],[],[],[],[],[]
    h=cfg["history_frames"]
    while len(labels)<cfg["batch_size"]:
        r = dataset[rng.integers(len(dataset))]
        if len(r.features)<h+steps:
            continue
        start = 0 if rng.random()<.75 else rng.integers(len(r.features)-h-steps+1)
        task = 3 if rng.random()<.70 else rng.integers(3)
        values = r.labels[start:start+h+steps,task]
        if not np.isfinite(values).all():
            continue
        data.append(r.features[start:start+h+steps])
        statics.append(r.static)
        temp.append((r.temperature-320)/130)
        tasks.append(task)
        labels.append(values)
        starts.append(start+h-1)
    return (torch.from_numpy(np.stack(data)),torch.from_numpy(np.stack(statics)),
            torch.tensor(temp,dtype=torch.float32),torch.tensor(tasks),torch.from_numpy(np.stack(labels)),
            torch.tensor(starts,dtype=torch.float32))


def objective(model, example, cfg, *, projection_noise=0., generator=None, overlap_weight=0., teacher_weight=0.):
    x,static,temp,task,y,origin = example
    h,dwell = cfg["history_frames"],cfg["dwell_frames"]
    attention,context,query = model.setup_history(x[:,:h],static,temp,task)
    route = perturb_projection(attention,projection_noise,generator)
    z = model.encode(x,static,route)
    z_init = z[:,:h]
    latent,scales = model.evolve(z_init, context, x.shape[1]-h)
    noisy,_ = model.evolve(z_init,context,x.shape[1]-h,torch.randn_like(latent))
    output = model.decode(latent,query,task)
    identity = model.decode(z,query,task)
    reference = y[:,h:]
    geo = (identity-y).square().mean()
    endpoint = (output-reference).square().mean()
    one = .5*((z[:,h].detach()-latent[:,0])/scales[:,0]).square().mean()+scales[:,0].log().mean()
    event = (task==3) & (y[:,h-1]<cfg["threshold"])
    risk = endpoint.new_zeros(())
    if event.any():
        logits = model.event_logits(noisy[event],z_init[event],context[event],origin[event])[:,dwell-1:]
        target = (reference[event].unfold(1,dwell,1)>=cfg["threshold"]).all(-1)
        at_risk = ~(target.cumsum(1)-target.long()).bool()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits,target.float(),reduction="none")
        risk = (loss*at_risk).sum(1).mean()
    # Penalize broadly diffuse supports without tying a latent to preset residues.
    locality = (attention.clamp_min(1e-7)*attention.clamp_min(1e-7).log()).sum(1).mean()+np.log(cfg["groups"])
    loss = .6*geo + 1.1*endpoint + .02*one + .45*risk - .016*locality
    if overlap_weight:
        loss = loss + overlap_weight*projection_overlap(attention)
    if teacher_weight:
        cost = model.local_forecast_loss(x[:,:h],static,temp,task,reference,cfg["threshold"],dwell,y[:,h-1])
        scale = cost.detach().mean(1,keepdim=True)+.025
        target_weights = (-cost.detach()/(.25*scale)).softmax(dim=1)
        pooled = attention.mean(2).clamp_min(1e-8)
        loss = loss + teacher_weight*(cost.mean()-(target_weights*pooled.log()).sum(1).mean())
    return loss


def projection_overlap(attention):
    normalized = torch.nn.functional.normalize(attention,dim=1)
    pairs = normalized.transpose(1,2)@normalized
    i,j = torch.triu_indices(pairs.shape[1],pairs.shape[1],offset=1,device=pairs.device)
    return pairs[:,i,j].mean()


def main():
    torch.set_num_threads(2)
    cohort,cfg,root,digest = protocol()
    folder = Path("runs/mdcath_instability")
    fit = json.loads((folder/"fit.json").read_bytes())
    if fit["registry_sha256"]!=digest or not fit.get("direct_hash"):
        raise ValueError("first-stage experiment must be complete")
    begin=time.perf_counter()
    data=load_dataset(root,cohort["train"],cfg["temperatures"],cfg["train_replicas"],cfg["frames"],cfg["groups"])
    fit["event_readout"] = {"commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                             "data_seconds":time.perf_counter()-begin,"planned_updates":720,
                             "train_steps":[8,16,32],"selection":"after validation, before final test"}
    print("loaded",len(data),flush=True)
    for mode,seed,n in ARM_SCHEDULE:
        start=time.perf_counter()
        limit={r["system"] for r in cohort["train"][:n]}
        subset=[r for r in data if r.name in limit]
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        model=RiskModel(cfg["groups"],cfg["slots"],mode)
        opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001)
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=30,eta_min=.0004)
        curve=[]
        for epoch in range(30):
            measured=[]
            for i in range(24):
                steps=(8,16,32)[i%3]
                loss=objective(model,draw_batch(subset,cfg,steps,rng),cfg)
                if not torch.isfinite(loss):
                    raise ArithmeticError("nonfinite hazard fit")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),4.)
                opt.step()
                measured.append(loss.item())
            curve.append(float(np.mean(measured)))
            schedule.step()
            if (epoch+1)%10==0:
                print(mode,seed,epoch+1,round(curve[-1],4),flush=True)
        p=folder/f"{mode}_{seed}.pt"
        torch.save(model.state_dict(),p)
        fit["fits"][p.stem]={"sha256":sha256(p.read_bytes()).hexdigest(),"seconds":time.perf_counter()-start,
                            "loss":curve,"traces":len(subset)}
        dump(folder/"fit.json",fit)


if __name__=="__main__":
    main()
