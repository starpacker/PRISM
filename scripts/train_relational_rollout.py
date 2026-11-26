"""Development-only training of hard atom relations and independent latent rollouts."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import time
import tomllib

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from prism.relational_rollout import CoupledGLE, RelationalProjection, canonical_roles, fixed_role_support
from scripts import run_atom_alignment as ex
from scripts.refine_atom_alignment import extras, static_metadata


CONFIG = Path("configs/relational_rollout.toml")
STORE = Path("artifacts/relational_rollout")
RESULT = Path("results/relational_rollout")
CA = int.from_bytes(hashlib.blake2b(b"CA", digest_size=2).digest(), "little") % 251 + 1
MODES = ("diagonal", "coupled", "markov")


class GeometryModel(nn.Module):
    """Shared geometry with task-conditioned decoding of a scalar or pair."""

    def __init__(self, cfg):
        super().__init__()
        d, w = cfg["coordinates"], cfg["width"]
        self.projection = RelationalProjection(d, cfg["atoms_per_slot"], w)
        self.observable = nn.Sequential(nn.Linear(d + w, 2 * w), nn.SiLU(), nn.Linear(2 * w, 2))
        self.ahead = nn.Sequential(nn.Linear(3 * d + w + 1, 2 * w), nn.SiLU(), nn.Linear(2 * w, 2))

    def read(self, z, task):
        q = self.projection.prompt(task)
        q = q.reshape(len(q), *([1] * (z.ndim - 2)), -1).expand(*z.shape[:-1], -1)
        return self.observable(torch.cat((z, q), -1))

    def predict_ahead(self, z, task, temp):
        return self.ahead(torch.cat((z.flatten(1), self.projection.prompt(task),
                                    (temp[:, None] - 400.) / 100.), -1))


def physical_trace(trace, query):
    if query.task == 5:
        name = query.key.split("/", 1)[1]
        target = next(q.y for q in trace.queries if q.task == 4 and q.key.split("/", 1)[1] == name)
    elif query.task == 8:
        return query.components
    else:
        target = query.y
    return np.column_stack((target, target))


def stat_table(rows, groups):
    all_stats = []
    for group in groups:
        # Quantities for scoring are calibrated entirely on the training split.
        values = np.stack([physical_trace(tr, q)[t] for tr, q, t, _ in (rows[i] for i in group)])
        all_stats.append(np.stack((values.mean(0), np.maximum(values.std(0), .025))))
    return np.stack(all_stats)


def state_truth(rows, offsets, device):
    values = np.stack([physical_trace(tr, q)[t + np.asarray(offsets)] for tr, q, t, _ in rows])
    return torch.as_tensor(values, dtype=torch.float32, device=device)


def geometry_batch(net, rows, device, support, *, exploration=0.):
    inputs = ex.batch(rows, device)
    meta = extras(rows, device)
    _, elem, _, role, task, _ = inputs
    fixed = fixed_role_support(canonical_roles(role, task), elem, meta["names"], CA,
                               net.projection.k) if support == "fixed" else None
    z, index = net.projection(*inputs, **meta, fixed=fixed, exploration=exploration)
    return inputs, meta, z, index


def future_xyz(rows, length, offsets, device):
    xyz = np.zeros((len(rows), len(offsets), length, 3), dtype=np.float32)
    for i, (tr, _, t, _) in enumerate(rows):
        xyz[i, :, :len(tr.elem)] = tr.xyz[t + np.asarray(offsets)]
    return torch.from_numpy(xyz).to(device)


def selected_future(net, rows, inputs, meta, index, offsets, device):
    xyz, elem, resid, role, task, _ = inputs
    future = future_xyz(rows, xyz.shape[2], offsets, device)
    return net.projection.encode(future, elem, resid, canonical_roles(role, task),
                                 meta["reference"], meta["names"], index)


def kin_score(decoded, task):
    """First-passage scores from emitted states, including the decoded rollout origin."""
    present = decoded[:, :, :1, 0]
    future = decoded[:, :, 1:]
    channel = future[..., 0]
    rising = ((channel - .25) * 24.).sigmoid()
    inside = ((.8 - channel) * 28.).sigmoid()
    starts_inside = ((.8 - present) * 28.).sigmoid()
    change = starts_inside * (1 - inside) + (1 - starts_inside) * inside
    occ = torch.where((task == 5)[:, None, None], change, rising)
    occ = torch.where((task == 9)[:, None, None], 1 - occ, occ)
    dwell = occ.unfold(-1, 3, 1).amin(-1).amax(-1)
    # The first detected A dwell takes precedence only if B has yet to occur.
    both = ((future - .25) * 24.).sigmoid().transpose(-1, -2)
    joint_dwell = both.unfold(-1, 3, 1).amin(-1)
    a, b = joint_dwell.unbind(-2)
    before = F.pad((1 - a).cumprod(-1)[..., :-1], (1, 0), value=1.)
    prior_b = (1 - b).cumprod(-1)
    a_first = (a * before * prior_b).sum(-1)
    return torch.where((task == 8)[:, None], a_first, dwell)


def draw_score(decoded, task):
    continuous = torch.isin(task, task.new_tensor(ex.CONT))
    return torch.where(continuous[:, None], decoded[:, :, -1, 0], kin_score(decoded, task))


def sample_rows(rows, indexes, rng, batch_size):
    return [rows[rng.choice(indexes[t])] for t in rng.integers(10, size=batch_size)]


def matched_preview(rows, n):
    rng = np.random.default_rng(71032)
    return [rows[i] for group in ex.training_set_index(rows) for i in rng.choice(group, min(n, len(group)), replace=False)]


@torch.inference_mode()
def geometry_metrics(net, rows, device, support, stats, batch, scale, mean):
    net.eval()
    per_task = defaultdict(list)
    for start in range(0, len(rows), batch):
        part = rows[start:start+batch]
        inputs, meta, z, idx = geometry_batch(net, part, device, support)
        task, temp = inputs[4:]
        targets = state_truth(part, [0], device)[:, 0]
        observed = net.read(z[:, -1], task) * stats[task, 1] + stats[task, 0]
        pred = net.predict_ahead(z, task, temp)
        continuous = torch.isin(task, task.new_tensor(ex.CONT))
        p = torch.where(continuous, pred[:, 0] * scale[task] + mean[task], pred[:, 0].sigmoid())
        y = np.array([r[3] for r in part])
        score = ex.score(p.cpu().numpy()[:, None], y, task.cpu().numpy())
        err = (observed-targets).abs().mean(-1).cpu().numpy()
        for n, ((tr, q, _, _), ids) in enumerate(zip(part, idx.cpu().numpy(), strict=True)):
            unique = np.unique(ids[ids >= 0])
            roles = q.mask[unique]
            ca = roles[np.array([tr.atom_labels[i].endswith(":CA") for i in unique])]
            per_task[q.task].append([err[n], score[n], len(unique), float(1 in roles and 2 in roles),
                                     float(1 in ca and 2 in ca)])
    return {t: dict(zip(("current_mae", "direct", "distinct", "both_regions", "both_ca"),
                        np.mean(values, 0).tolist(), strict=True)) for t, values in per_task.items()}


def fit_geometry(cfg, seed, device, rows, groups, preview, support, stats, mu, sd):
    net = GeometryModel(cfg).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.0016)
    rate = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["projection_steps"], eta_min=.0002)
    rng = np.random.default_rng(seed)
    losses, curve = [], []
    start = time.monotonic()
    for step in range(1, cfg["projection_steps"] + 1):
        net.train()
        part = sample_rows(rows, groups, rng, cfg["batch_size"])
        explore = max(0., .8*(1-step/(.66*cfg["projection_steps"])))
        used = "fixed" if support == "free" and step % 3 == 0 and step <= 700 else support
        inputs, meta, z, index = geometry_batch(net, part, device, used, exploration=explore)
        task, temp = inputs[4:]
        geom = net.read(z, task)
        target = state_truth(part, [-2,-1,0], device)
        standard = (target - stats[task, None, 0]) / stats[task, None, 1]
        loss = F.smooth_l1_loss(geom, standard)
        if step % 3 == 0:
            shifts = (4, 16)
            future = selected_future(net, part, inputs, meta, index, shifts, device)
            labels = (state_truth(part, shifts, device) - stats[task, None, 0]) / stats[task, None, 1]
            loss = loss + .6 * F.smooth_l1_loss(net.read(future, task), labels)
        ahead = net.predict_ahead(z, task, temp)[:, 0]
        y = torch.tensor([r[3] for r in part], device=device, dtype=torch.float32)
        which = torch.isin(task, task.new_tensor(ex.CONT))
        dis = F.smooth_l1_loss(ahead, (y - mu[task]) / sd[task], reduction="none")
        event = F.binary_cross_entropy_with_logits(ahead, y, reduction="none")
        loss = loss + .35 * torch.where(which, dis, event).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Failed fit {seed} {support} {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.)
        opt.step()
        rate.step()
        losses.append(float(loss.detach()))
        if step in cfg["projection_checkpoints"]:
            validation = geometry_metrics(net, preview, device, support, stats, cfg["batch_size"], sd, mu)
            curve.append(dict(step=step, validation=validation))
            print("geometry",support,seed,step,validation[4], flush=True)
    marker = STORE / f"geometry_{support}_{seed}"
    torch.save({"model":net.state_dict(),"stats":stats.cpu()},marker.with_suffix(".pt"))
    ex.save(marker.with_suffix(".json"),dict(seed=seed,support=support,
            losses=losses,curve=curve,seconds=time.monotonic()-start,parameters=sum(p.numel() for p in net.parameters()),
            sha256=ex.sha(marker.with_suffix(".pt"))))
    return net.eval().requires_grad_(False)


def score_latent(samples, desired, scale):
    main = ((samples-desired[:, None])/scale).abs().mean()
    spread = .5 * ((samples-samples.roll(1,1))/scale).abs().mean()
    return main-spread


def fit_dynamics(cfg, seed, device, rows, groups, preview, support, stats, mu, sd, net):
    torch.manual_seed(seed+6827)
    rng = np.random.default_rng(seed + 27)
    dyn = {m:CoupledGLE(cfg["coordinates"],m).to(device) for m in MODES}
    opts = {m:torch.optim.AdamW(net.parameters(),lr=.003) for m,net in dyn.items()}
    shifts = cfg["latent_leads"]
    losses = {m:[] for m in MODES}
    curve = []
    start = time.monotonic()
    estimate = []
    with torch.no_grad():
        for _ in range(12):
            data = sample_rows(rows, groups, rng, cfg["batch_size"])
            _, _, z, _ = geometry_batch(net, data, device, support)
            estimate.append(z)
        zscale = torch.cat(estimate).std((0,1)).clamp_min(.04)
    for step in range(1,cfg["dynamics_steps"]+1):
        part = sample_rows(rows,groups,rng,cfg["batch_size"])
        with torch.no_grad():
            x,meta,z,index=geometry_batch(net,part,device,support)
            target=selected_future(net,part,x,meta,index,shifts,device)
            task,temp=x[4:]
            y = torch.tensor([r[3] for r in part], device=device, dtype=torch.float32)
        nz = torch.randn(len(part),cfg["fit_draws"],16,cfg["coordinates"],2,device=device)
        for m,model in dyn.items():
            sample=model(z,task,temp,16,cfg["fit_draws"],noise=nz)
            loss=score_latent(sample[:,:,np.asarray(shifts)-1],target,zscale)
            path=torch.cat((z[:,None,-1:].expand(-1,sample.shape[1],-1,-1),sample),dim=2)
            read=net.read(path,task) * stats[task,None,None,1] + stats[task,None,None,0]
            pred=draw_score(read,task)
            error=((pred-y[:,None])/sd[task,None]).abs().mean(-1)
            continuous=torch.isin(task,task.new_tensor(ex.CONT))
            task_loss=torch.where(continuous,error,(pred.mean(-1)-y).square()).mean()
            loss=loss+.25*task_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Failed dynamics {seed} {support} {m} {step}")
            opts[m].zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opts[m].step()
            losses[m].append(float(loss.detach()))
        if step in cfg["dynamics_checkpoints"]:
            metrics,_=evaluate_dynamics(cfg,seed,net,dyn,preview,device,support,stats,zscale,raw=False)
            curve.append(dict(step=step,metrics=metrics))
            print("dynamics",support,seed,step,{m:metrics[m]["4"] for m in dyn},flush=True)
    marker=STORE/f"dynamics_{support}_{seed}"
    torch.save({"models":{m:x.state_dict() for m,x in dyn.items()},"zscale":zscale.cpu()},marker.with_suffix(".pt"))
    ex.save(marker.with_suffix(".json"),dict(seed=seed,support=support,losses=losses,
            curve=curve,seconds=time.monotonic()-start,sha256=ex.sha(marker.with_suffix(".pt"))))
    return dyn,zscale


@torch.inference_mode()
def evaluate_dynamics(cfg, seed, net, dyn, rows, device, support, stats, scale, *, raw=True):
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    raw_records = []
    generator=torch.Generator(device=device).manual_seed(seed+17)
    shifts=cfg["latent_leads"]
    for start in range(0,len(rows),cfg["batch_size"]):
        part=rows[start:start+cfg["batch_size"]]
        inputs,meta,z,index=geometry_batch(net,part,device,support)
        task,temp=inputs[4:]
        future=selected_future(net,part,inputs,meta,index,shifts,device)
        noise=torch.randn((len(part),cfg["val_draws"],16,cfg["coordinates"],2),device=device,generator=generator)
        generated={m:model(z,task,temp,16,cfg["val_draws"],noise=noise) for m,model in dyn.items()}
        generated["persistent"]=z[:,None,-1:].expand(-1,1,16,-1)
        generated["coupled_no_init"]=dyn["coupled"](z,task,temp,16,cfg["val_draws"],noise=noise,zero_aux=True)
        target = np.array([r[3] for r in part])
        for m,path in generated.items():
            latent=((path[:,:,np.asarray(shifts)-1].mean(1)-future)/scale).abs().mean(-1).cpu().numpy()
            origin=z[:,None,-1:].expand(-1,path.shape[1],-1,-1)
            full=net.read(torch.cat((origin,path),2),task)*stats[task,None,None,1]+stats[task,None,None,0]
            outputs=draw_score(full,task).cpu().numpy()
            task_scores=ex.score(outputs,target,task.cpu().numpy())
            for i,(tr,q,t,y) in enumerate(part):
                record=[float(task_scores[i]),*latent[i].tolist()]
                grouped[m][str(q.task)][tr.protein].append(record)
                if raw:
                    raw_records.append(dict(protein=tr.protein,task=q.task,query=q.key,time=t,temp=tr.temp,
                                            replica=tr.replica,method=m,seed=seed,support=support,target=y,
                                            forecast=float(outputs[i].mean()),score=record[0],latent_mae=record[1:]))
    metrics = {m:{t:np.mean([np.mean(v,axis=0) for v in g.values()],axis=0).tolist() for t,g in tasks.items()}
               for m,tasks in grouped.items()}
    return metrics,raw_records


def worker(cfg, seed, device, rows, dev, supports):
    torch.set_num_threads(1)
    groups=ex.training_set_index(rows)
    stats=torch.as_tensor(stat_table(rows,groups),dtype=torch.float32,device=device)
    mu,sd=[torch.as_tensor(x,device=device) for x in ex.normalization(rows)]
    preview=matched_preview(dev,cfg["validation_per_task"])
    for support in supports:
        torch.manual_seed(seed)
        net=fit_geometry(cfg,seed,device,rows,groups,preview,support,stats,mu,sd)
        dyn,scale=fit_dynamics(cfg,seed,device,rows,groups,preview,support,stats,mu,sd,net)
        begin=time.monotonic()
        metrics,raw=evaluate_dynamics(cfg,seed,net,dyn,dev,device,support,stats,scale)
        path=RESULT/f"{support}_{seed}_raw.json.gz"
        import gzip
        with gzip.open(path,"wt") as out:
            json.dump(raw,out,allow_nan=False)
        geometry=geometry_metrics(net,dev,device,support,stats,cfg["batch_size"],sd,mu)
        ex.save(RESULT/f"{support}_{seed}.json",dict(support=support,seed=seed,metric_order=["score",*cfg["latent_leads"]],
                geometry=geometry,rollout=metrics,cases=len(dev),raw_sha256=ex.sha(path),seconds=time.monotonic()-begin))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supports",nargs="+",choices=("fixed","free"),default=["fixed","free"])
    args=parser.parse_args()
    cfg=tomllib.loads(CONFIG.read_text())
    for folder in (STORE,RESULT):
        folder.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    rows=ex.cases(ex.read("train",ex.CFG["train_replicas"]),True)
    dev=ex.cases(ex.read("validation",[ex.CFG["validation_replica"]]))
    static_metadata(rows)
    static_metadata(dev)
    ex.save(STORE/"protocol.json",dict(code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            config=cfg,config_sha256=ex.sha(CONFIG),split_sha256=ex.sha(ex.MANIFEST),seconds=time.monotonic()-start,
            train=ex.coverage(rows),development=ex.coverage(dev),supports=args.supports))
    ctx=mp.get_context("fork")
    jobs=[ctx.Process(target=worker,args=(cfg,seed,f"cuda:{i}",rows,dev,args.supports)) for i,seed in enumerate(cfg["seeds"])]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join()
    if any(job.exitcode for job in jobs):
        raise RuntimeError(f"Fit process exit status: {[job.exitcode for job in jobs]}")


if __name__=="__main__":
    main()
