"""Development fit of utility-supervised supports and sampled state changes."""

import argparse
from collections import defaultdict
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

from prism.regime_rollout import RegimeRollout, first_dwell, regime_labels, utility_rank
from prism.relational_rollout import canonical_roles, fixed_role_support
from scripts import run_atom_alignment as ex
from scripts.evaluate_relational_rollout import hard_readout
from scripts.refine_atom_alignment import extras, static_metadata
from scripts.train_relational_rollout import (CA, GeometryModel, STORE as OLD, draw_score,
    geometry_batch, geometry_metrics, matched_preview, sample_rows, score_latent, selected_future,
    state_truth)


CFG = Path("configs/regime_rollout.toml")
RUN = Path("artifacts/regime_rollout")
RESULT = Path("results/regime_rollout")
SHIFTS = (1, 4, 8, 16)
ALL = tuple(range(1, 17))


def fitted_geometry(seed, kind, cfg, device):
    path = OLD / f"geometry_{kind}_{seed}.pt"
    checksum = json.loads(path.with_suffix(".json").read_text())["sha256"]
    if ex.sha(path) != checksum:
        raise RuntimeError(f"Unexpected initialization checkpoint: {path}")
    state = torch.load(path, weights_only=True, map_location=device)
    model = GeometryModel(cfg).to(device)
    model.load_state_dict(state["model"])
    return model, state["stats"]


def truth_tensor(part, device):
    return torch.tensor([r[3] for r in part], dtype=torch.float32, device=device)


def diagnostic_maps(net, inputs, meta, exploration):
    xyz, elem, resid, role, task, _ = inputs
    role = canonical_roles(role, task)
    projection = net.projection
    return (
        projection(*inputs, **meta, exploration=0.),
        projection(*inputs, **meta, exploration=exploration),
        projection(*inputs, **meta, fixed=fixed_role_support(
            role, elem, meta["names"], CA, projection.k)),
    )


def candidate_scores(net, inputs, meta, maps):
    xyz, elem, resid, role, task, _ = inputs
    role = canonical_roles(role, task)
    projection = net.projection
    raw = projection.router(xyz, elem, resid, role, projection.prompt(task),
                            meta["reference"], meta["names"])
    local = raw.log_softmax(-1)
    scores = []
    for _, ids in maps:
        valid = ids >= 0
        chosen = local.gather(-1, ids.clamp_min(0)).masked_fill(~valid, 0.)
        scores.append((chosen.sum(-1) / valid.sum(-1).clamp_min(1)).mean(-1))
    return torch.stack(scores, -1)


def projection_cost(net, z, task, temp, value, truth, mu, sd):
    fit = F.smooth_l1_loss(net.read(z, task), value, reduction="none").mean((1, 2))
    pred = net.predict_ahead(z, task, temp)[:, 0]
    risk = F.binary_cross_entropy_with_logits(pred, truth, reduction="none")
    regression = F.smooth_l1_loss(pred, (truth - mu[task]) / sd[task], reduction="none")
    return fit + .4 * torch.where(torch.isin(task, task.new_tensor(ex.CONT)), regression, risk)


def optimize_geometry(seed, cfg, rollout, device, rows, groups, sample, mu, sd):
    net, stats = fitted_geometry(seed, "fixed", rollout, device)
    original, _ = fitted_geometry(seed, "free", rollout, device)
    net.projection.router.load_state_dict(original.projection.router.state_dict())
    net.projection.set_scores.load_state_dict(original.projection.set_scores.state_dict())
    del original
    rng = np.random.default_rng(seed + 280)
    opt = torch.optim.AdamW(net.parameters(), lr=.0012)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["projection_updates"], eta_min=.00015)
    trace, history = [], []
    start = time.monotonic()
    for step in range(1, cfg["projection_updates"] + 1):
        net.train()
        part = sample_rows(rows,groups,rng,cfg["batch_size"])
        inputs = ex.batch(part,device)
        meta = extras(part,device)
        task,temp=inputs[4:]
        value=(state_truth(part,[-2,-1,0],device)-stats[task,None,0])/stats[task,None,1]
        truth=truth_tensor(part,device)
        maps=diagnostic_maps(net,inputs,meta,.48)
        costs=torch.stack([projection_cost(net,z,task,temp,value,truth,mu,sd)
                           for z,_ in maps],-1)
        rank=utility_rank(candidate_scores(net,inputs,meta,maps),costs,temperature=.18)
        if step % 3 == 0:
            zs=selected_future(net,part,inputs,meta,maps[0][1],SHIFTS,device)
            future=(state_truth(part,SHIFTS,device)-stats[task,None,0])/stats[task,None,1]
            auxiliary=F.smooth_l1_loss(net.read(zs,task),future)
        else:
            auxiliary=0.
        loss=(costs*costs.new_tensor([.45,.25,.30])).sum(-1).mean()+.65*rank+.35*auxiliary
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite utility training loss {seed} #{step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
        opt.step()
        scheduler.step()
        history.append([float(v) for v in (loss.detach(), costs[:,0].mean().detach(), rank.detach())])
        if step in cfg["projection_checks"]:
            results=geometry_metrics(net,sample,device,"free",stats,cfg["batch_size"],sd,mu)
            trace.append(dict(step=step,metrics=results))
            print("utility",seed,step,results[4],flush=True)
    path=RUN/f"geometry_utility_{seed}.pt"
    torch.save(dict(model=net.state_dict(),stats=stats.cpu()),path)
    ex.save(path.with_suffix(".json"),dict(seed=seed,curve=trace,losses=history,seconds=time.monotonic()-start,
            sha256=ex.sha(path)))
    return net.eval().requires_grad_(False),stats


def anchor(net,z,task):
    """Anchor two latent channels to learned geometric observable readouts."""
    return torch.cat((net.read(z,task),z[...,2:]),-1)


def rollout_batch(net, part, device, *, with_target):
    with torch.no_grad():
        inputs, meta, z, index=geometry_batch(net,part,device,"free")
        task,temp=inputs[4:]
        t=torch.tensor([x[2] for x in part],dtype=temp.dtype,device=device)
        initial=anchor(net,z,task)
        if with_target:
            future=selected_future(net,part,inputs,meta,index,SHIFTS,device)[...,2:]
        else:
            future=None
    return initial,task,temp,t,index,future


def decode(path, stats, task):
    physical=path[...,:2]*stats[task,None,None,1]+stats[task,None,None,0]
    fraction=torch.isin(task,task.new_tensor((1,3,6,7,8,9)))
    distance=torch.isin(task,task.new_tensor((4,5)))
    physical=torch.where(fraction[:,None,None,None],physical.clamp(0.,1.),physical)
    return torch.where(distance[:,None,None,None],physical.clamp_min(0.),physical)


def components_loss(model, net, part, device, stats, sd, cfg):
    hist,task,temp,t,_,latent=rollout_batch(net,part,device,with_target=True)
    measured=state_truth(part,(0,*ALL),device)
    which=torch.isin(task,task.new_tensor(ex.CONT))
    label=regime_labels(measured,task,stats[task,1,0])
    true_event=truth_tensor(part,device)
    if not torch.equal((label>0)[~which],true_event[~which].bool()):
        raise ValueError("Regime dwell labels disagree with the registered task")
    logits,_,_=model.components(hist,task,temp,t)
    classification=F.cross_entropy(logits,label)
    draws=cfg["fit_draws"]
    z=model(hist,task,temp,16,draws,regime=label[:,None].expand(-1,draws),origin=t)
    observed=(measured[:,1:]-stats[task,None,0])/stats[task,None,1]
    physical=score_latent(z[...,:2],observed,1.)
    endpoint=score_latent(z[:,:,-1:,:2],observed[:,-1:],1.)
    shape_scale=latent.std((0,1),unbiased=False).clamp_min(.07)
    geometry=score_latent(z[:,:,np.asarray(SHIFTS)-1,2:],latent,shape_scale)
    render=decode(torch.cat((hist[:,None,-1:].expand(-1,draws,-1,-1),z),2),stats,task)
    soft=draw_score(render,task).mean(-1)
    event_loss=torch.where(which,(soft-true_event).abs()/sd[task],
                            (soft-true_event).square()).mean()
    loss=.50*classification + physical + .35*endpoint + .13*geometry + .25*event_loss
    return loss,[float(x.detach()) for x in (classification,physical,endpoint,geometry,event_loss)]


@torch.inference_mode()
def evaluate(model,net,rows,seed,stats,cfg,device,out_path=None):
    import contextlib
    model.eval()
    generator=torch.Generator(device=device).manual_seed(seed+349)
    score=defaultdict(lambda:defaultdict(list))
    examples={}
    begin=time.monotonic()
    with gzip.open(out_path,"wt") if out_path is not None else contextlib.nullcontext() as stream:
        for start in range(0,len(rows),cfg["batch_size"]):
            part=rows[start:start+cfg["batch_size"]]
            hist,task,temp,t,index,_=rollout_batch(net,part,device,with_target=False)
            draws=cfg["validation_draws"]
            logit,_,_=model.components(hist,task,temp,t)
            sampled=torch.multinomial(logit.softmax(-1),draws,replacement=True,generator=generator)
            noise=torch.randn((len(part),draws,16,hist.shape[-1],2),device=device,generator=generator)
            forecast=model(hist,task,temp,16,draws,noise=noise,regime=sampled,origin=t)
            full=torch.cat((hist[:,None,-1:].expand(-1,draws,-1,-1),forecast),2)
            values=decode(full,stats,task)
            predictions=hard_readout(values,task)
            true_path=state_truth(part,(0,*ALL),device)
            labels=torch.tensor([x[3] for x in part],dtype=values.dtype,device=device)
            obs=hard_readout(true_path[:,None],task)[:,0]
            torch.testing.assert_close(obs,labels,rtol=1.e-5,atol=1.e-5)
            scorer=ex.score(predictions.cpu().numpy(),labels.cpu().numpy(),task.cpu().numpy())
            eligible=first_dwell(values.flatten(0,1),task.repeat_interleave(draws)).reshape(len(part),draws)
            truth_onset=first_dwell(true_path,task)
            for i,(tr,q,origin,y) in enumerate(part):
                record=[float(scorer[i]),float(predictions[i].mean()),
                        float((eligible[i]>0).float().mean()),float(truth_onset[i]>0)]
                score[q.task][tr.protein].append(record)
                if stream is None:
                    continue
                stream.write(json.dumps(dict(protein=tr.protein,query=q.key,origin=origin,temp=tr.temp,
                    replica=tr.replica,task=q.task,score=record[0],forecast=record[1],
                    event_rate=record[2],target=y,truth_onset=int(truth_onset[i])),allow_nan=False)+"\n")
                if q.task not in examples:
                    examples[q.task]=dict(protein=tr.protein,query=q.key,origin=origin,temp=tr.temp,
                        replica=tr.replica,index=index[i].tolist(),latents=forecast[i,:4].tolist(),
                        observables=values[i,:4].tolist(),regimes=sampled[i,:4].tolist())
    result={k:np.mean([np.mean(values,axis=0) for values in per_protein.values()],axis=0).tolist()
            for k,per_protein in score.items()}
    return result,examples,time.monotonic()-begin


def fit_dynamics(net,stats,rows,groups,preview,dev,seed,cfg,device,kind,sd):
    opt_seed=seed+7001
    torch.manual_seed(opt_seed)
    rng=np.random.default_rng(opt_seed)
    model=RegimeRollout(net.projection.values.out_features*4).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0012,weight_decay=.0005)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg["dynamics_updates"],eta_min=.00015)
    start=time.monotonic()
    curve,losses=[],[]
    for step in range(1,cfg["dynamics_updates"]+1):
        model.train()
        part=sample_rows(rows,groups,rng,cfg["batch_size"])
        loss,details=components_loss(model,net,part,device,stats,sd,cfg)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite rollout {kind} {seed} #{step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        scheduler.step()
        losses.append([float(loss.detach()),*details])
        if step in cfg["dynamics_checks"]:
            metrics,_,_=evaluate(model,net,preview,seed,stats,cfg,device)
            curve.append(dict(step=step,metrics=metrics))
            print("regime",kind,seed,step,"distance",metrics[4],"instability",metrics[3],flush=True)
    path=RUN/f"dynamics_{kind}_{seed}.pt"
    torch.save(dict(model=model.state_dict()),path)
    ex.save(path.with_suffix(".json"),dict(seed=seed,kind=kind,curve=curve,losses=losses,
            seconds=time.monotonic()-start,sha256=ex.sha(path)))
    raw=RESULT/f"{kind}_{seed}.jsonl.gz"
    metrics,examples,seconds=evaluate(model,net,dev,seed,stats,cfg,device,raw)
    with gzip.open(RESULT/f"paths_{kind}_{seed}.json.gz","wt") as stream:
        json.dump(examples,stream,allow_nan=False)
    ex.save(RESULT/f"{kind}_{seed}.json",dict(seed=seed,kind=kind,seconds=seconds,
            metric_order=["score","forecast","generated_event_rate","observed_event_rate"],
            metrics=metrics,raw_sha256=ex.sha(raw)))


def worker(cfg, rollout, seed, device, rows, dev, arms):
    torch.set_num_threads(1)
    groups=ex.training_set_index(rows)
    mu,sd=[torch.as_tensor(x,device=device) for x in ex.normalization(rows)]
    preview=matched_preview(dev,cfg["validation_per_task"])
    for arm in arms:
        torch.manual_seed(seed)
        if arm=="utility":
            net,stats=optimize_geometry(seed,cfg,rollout,device,rows,groups,preview,mu,sd)
        else:
            net,stats=fitted_geometry(seed,"free",rollout,device)
            net.eval().requires_grad_(False)
        audit=geometry_metrics(net,dev,device,"free",stats,cfg["batch_size"],sd,mu)
        ex.save(RESULT/f"geometry_{arm}_{seed}.json",audit)
        fit_dynamics(net,stats,rows,groups,preview,dev,seed,cfg,device,arm,sd)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms",nargs="+",choices=("utility","incumbent"),default=["utility","incumbent"])
    args=parser.parse_args()
    cfg=tomllib.loads(CFG.read_text())
    previous=json.loads((OLD/"protocol.json").read_text())
    if previous["split_sha256"] != ex.sha(ex.MANIFEST):
        raise ValueError("Development split differs from the prior fit")
    for path in (RUN,RESULT):
        path.mkdir(exist_ok=True,parents=True)
    rows=ex.cases(ex.read("train",ex.CFG["train_replicas"]),True)
    dev=ex.cases(ex.read("validation",[ex.CFG["validation_replica"]]))
    static_metadata(rows)
    static_metadata(dev)
    ex.save(RUN/"protocol.json",dict(code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        train_split=ex.sha(ex.MANIFEST), config=cfg, config_sha256=ex.sha(CFG),
        previous=ex.sha(OLD/"protocol.json"), arms=args.arms, train=len(rows), development=len(dev)))
    ctx=mp.get_context("fork")
    jobs=[ctx.Process(target=worker,args=(cfg,previous["config"],seed,f"cuda:{i}",rows,dev,args.arms))
          for i,seed in enumerate(cfg["seeds"])]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join()
    if any(job.exitcode!=0 for job in jobs):
        raise RuntimeError(f"Fit exit status: {[j.exitcode for j in jobs]}")


if __name__=="__main__":
    main()
