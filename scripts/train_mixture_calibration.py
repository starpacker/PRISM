"""Fine-tune the full sampled mixture, with a matched transition-loss ablation."""

from collections import defaultdict
from dataclasses import dataclass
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

from prism.mixture_calibration import calibration_terms, hard_event
from prism.regime_rollout import RegimeRollout, longest_dwell, regime_labels
from scripts import run_atom_alignment as ex
from scripts.evaluate_regime_secondary import REGISTRY, read_development, load_weights
from scripts.refine_atom_alignment import static_metadata
from scripts.train_regime_rollout import (ALL, RUN as SOURCE, GeometryModel, decode,
    matched_preview, rollout_batch, state_truth)
from scripts.train_relational_rollout import STORE

CFG = Path("configs/mixture_calibration.toml")
RUN = Path("artifacts/mixture_calibration")
RESULT = Path("results/mixture_calibration")
ARMS = ("initial", "mixture", "transitions")


@dataclass
class Encoded:
    history: torch.Tensor
    task: torch.Tensor
    temp: torch.Tensor
    time: torch.Tensor
    truth: torch.Tensor

    def select(self, index):
        return Encoded(self.history[index], self.task[index], self.temp[index], self.time[index], self.truth[index])


@torch.inference_mode()
def encode(net, rows, device, cfg):
    values = [[] for _ in range(5)]
    for offset in range(0, len(rows), cfg["projection_batch"]):
        part = rows[offset:offset + cfg["projection_batch"]]
        hist,task,temp,t,_,_ = rollout_batch(net, part, device, with_target=False)
        data = hist,task,temp,t,state_truth(part,(0,*ALL),device)
        for col, tensor in zip(values,data,strict=True):
            col.append(tensor)
        if (offset // cfg["projection_batch"] + 1) % 150 == 0:
            print(device,"encoded",offset+len(part),"/",len(rows),flush=True)
    return Encoded(*(torch.cat(parts).clone() for parts in values))


def weights_and_paths(model, data, draws):
    logits, _, _ = model.components(data.history, data.task, data.temp, data.time)
    regime = torch.arange(4, device=logits.device).repeat_interleave(draws)
    modes = regime[None].expand(len(logits), -1)
    future = model(data.history, data.task, data.temp, 16, modes.shape[1], regime=modes, origin=data.time)
    origin = data.history[:, None, -1:].expand(-1, modes.shape[1], -1, -1)
    weights = logits.softmax(-1).repeat_interleave(draws, dim=1) / draws
    return logits,weights,torch.cat((origin,future),2)


def fit(model, data, preview, preview_rows, stats, seed, cfg, arm):
    start=time.monotonic()
    rng=np.random.default_rng(seed+4834)
    torch.manual_seed(seed+752)
    device=data.history.device
    indexes=[torch.where(data.task==q)[0].cpu().numpy() for q in range(10)]
    base=torch.tensor(cfg["weights"],dtype=stats.dtype,device=device)
    if arm=="mixture":
        base[-2:]=0.
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=.0005)
    anneal=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg["updates"],eta_min=.00010)
    curve,loss_trace=[],[]
    labels=regime_labels(data.truth,data.task,stats[data.task,1,0])
    for step in range(1,cfg["updates"]+1):
        model.train()
        idx=np.array([rng.choice(indexes[q]) for q in rng.integers(10,size=cfg["batch_size"])])
        batch=data.select(idx)
        logits,weight,path=weights_and_paths(model,batch,cfg["draws_per_regime"])
        physical=decode(path,stats,batch.task)
        u=step/cfg["updates"]
        temperature=(1-u)*cfg["temperature"][0]+u*cfg["temperature"][1]
        terms=calibration_terms(physical,batch.truth,batch.task,weight,stats,temperature)
        pieces=torch.stack(terms,dim=-1).mean(0)
        objective=(pieces*base).sum()+cfg["class_weight"]*F.cross_entropy(logits,labels[idx])
        if not torch.isfinite(objective):
            raise FloatingPointError(f"{seed} {arm}: nonfinite mixture loss at {step}")
        opt.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
        opt.step()
        anneal.step()
        loss_trace.append([float(objective.detach()),*pieces.detach().tolist()])
        if step in cfg["checks"]:
            preview_scores,_=evaluate(model,preview,preview_rows,stats,seed,cfg)
            curve.append(dict(step=step,metrics=preview_scores))
            print(arm,seed,step,"contact",preview_scores[5],"instability",preview_scores[3],flush=True)
    return dict(seconds=time.monotonic()-start,losses=loss_trace,curve=curve)


def sample_paths(model, history, task, temp, time, draws, rng):
    """Draw from the complete mixture using only the initial conditions."""
    logits,_,_=model.components(history,task,temp,time)
    n,_,coordinates = history.shape
    uniform = torch.rand(n,draws,device=history.device,generator=rng)
    mode = (uniform[...,None] > logits.softmax(-1).cumsum(-1)[:,None]).sum(-1).clamp_max(3)
    noise = torch.randn((n,draws,16,coordinates,2),device=history.device,generator=rng)
    future = model(history,task,temp,16,draws,regime=mode,noise=noise,origin=time)
    return future,mode


@torch.inference_mode()
def evaluate(model, data, rows, stats, seed, cfg, out=None):
    model.eval()
    counts=defaultdict(lambda:defaultdict(list))
    examples={}
    rng=torch.Generator(device=data.history.device).manual_seed(seed+223)
    draws=cfg["scoring_draws"]
    with gzip.open(out,"wt") if out is not None else _null_output() as stream:
        for offset in range(0,len(rows),cfg["evaluation_batch"]):
            part=rows[offset:offset+cfg["evaluation_batch"]]
            d=data.select(slice(offset,offset+len(part)))
            future,mode=sample_paths(model,d.history,d.task,d.temp,d.time,draws,rng)
            origin=d.history[:,None,-1:].expand(-1,draws,-1,-1)
            physical=decode(torch.cat((origin,future),2),stats,d.task)
            event=hard_event(physical,d.task)
            original=hard_event(d.truth[:,None],d.task)[:,0]
            continuous=torch.isin(d.task,d.task.new_tensor(ex.CONT))
            predicted=torch.where(continuous[:,None],physical[:,:,-1,0],event.to(physical.dtype))
            true_prediction=torch.where(continuous,d.truth[:,-1,0],original.to(physical.dtype))
            truth=np.array([y for _,_,_,y in part])
            torch.testing.assert_close(true_prediction.cpu(),torch.as_tensor(truth,dtype=physical.dtype),
                                       rtol=1.e-5,atol=1.e-5)
            score=ex.score(predicted.cpu().numpy(),truth,d.task.cpu().numpy())
            probabilities=event.float().mean(-1)
            actual_dwell=longest_dwell(d.truth,d.task)
            proposed_dwell=longest_dwell(physical.flatten(0,1),d.task.repeat_interleave(draws)).reshape(len(part),draws)
            wrong_branch=(event & (mode==0)).sum(-1)
            zero_branch=(mode==0).sum(-1)
            values=torch.stack((predicted.mean(-1),probabilities,proposed_dwell.mean(-1,dtype=physical.dtype),
                               actual_dwell.to(physical.dtype),wrong_branch,zero_branch),dim=-1).cpu().numpy()
            for i,(tr,q,t,y) in enumerate(part):
                outcome=[float(score[i]),*values[i].tolist()]
                counts[q.task][tr.protein].append(outcome)
                if stream is not None:
                    stream.write(json.dumps(dict(protein=tr.protein,replica=tr.replica,temp=tr.temp,
                        origin=t,task=q.task,query=q.key,target=y,score=outcome[0],
                        generated_mean=outcome[1],event_rate=outcome[2],draw_dwell=outcome[3],
                        true_dwell=outcome[4],no_event_branch_switches=outcome[5],
                        no_event_branch_draws=outcome[6]),allow_nan=False)+"\n")
                    if q.task not in examples:
                        examples[q.task]=dict(protein=tr.protein,query=q.key,origin=t,
                            future=future[i,:4].tolist(),physical=physical[i,:4].tolist(),regime=mode[i,:4].tolist())
    metrics={q:np.mean([np.mean(v,axis=0) for v in proteins.values()],axis=0).tolist()
             for q,proteins in counts.items()}
    return metrics,examples


def _null_output():
    from contextlib import nullcontext
    return nullcontext()


def worker(seed, device, cfg, old, rows, preview, dev, second):
    torch.set_num_threads(1)
    start=time.monotonic()
    meta=load_weights(SOURCE/f"geometry_utility_{seed}.pt",device)
    encoder=GeometryModel(old["config"]).to(device).eval()
    encoder.load_state_dict(meta["model"])
    original=load_weights(SOURCE/f"dynamics_utility_{seed}.pt",device)["model"]
    data=encode(encoder,rows,device,cfg)
    preview_data=encode(encoder,preview,device,cfg)
    dev_data=encode(encoder,dev,device,cfg)
    second_data=encode(encoder,second,device,cfg)
    ex.save(RUN/f"encoded_{seed}.json",dict(train=len(rows),preview=len(preview),development=len(dev),
        secondary=len(second),seconds=time.monotonic()-start))
    print(seed,"cached projections",round(time.monotonic()-start,1),flush=True)
    del encoder
    stats=meta["stats"]
    for arm in ARMS:
        model=RegimeRollout(old["config"]["coordinates"]).to(device)
        model.load_state_dict(original)
        info=fit(model,data,preview_data,preview,stats,seed,cfg,arm) if arm!="initial" else dict(seconds=0.)
        path=RUN/f"{arm}_{seed}.pt"
        torch.save(dict(model=model.state_dict()),path)
        ex.save(path.with_suffix(".json"),dict(seed=seed,arm=arm,sha256=ex.sha(path),**info))
        for name,cases,encoded in (("primary",dev,dev_data),("secondary",second,second_data)):
            begin=time.monotonic()
            key=f"{name}_{arm}_{seed}"
            raw=RESULT/f"{key}.jsonl.gz"
            scores,paths=evaluate(model,encoded,cases,stats,seed,cfg,raw)
            ex.save(RESULT/f"{key}.json",dict(scores=scores,seconds=time.monotonic()-begin,
                    sha256=ex.sha(raw),rows=len(cases)))
            if name=="primary":
                with gzip.open(RESULT/f"paths_{arm}_{seed}.json.gz","wt") as stream:
                    json.dump(paths,stream)
            print(name,arm,seed,"contact",scores[5],"distance",scores[4][0],flush=True)


def main():
    config=tomllib.loads(CFG.read_text())
    old=json.loads((STORE/"protocol.json").read_text())
    source=json.loads((SOURCE/"protocol.json").read_text())
    if source["train_split"] != ex.sha(ex.MANIFEST):
        raise ValueError("Frozen parent used another development split")
    for p in (RUN,RESULT):
        p.mkdir(parents=True,exist_ok=True)
    entire=ex.cases(ex.read("train",ex.CFG["train_replicas"]),True)
    groups=ex.training_set_index(entire)
    rng=np.random.default_rng(26113603)
    chosen=np.concatenate([rng.choice(index,config["train_per_task"],replace=False) for index in groups])
    rows=[entire[i] for i in chosen]
    del entire
    dev=ex.cases(ex.read("validation",[ex.CFG["validation_replica"]]))
    second=ex.cases(read_development(json.loads(REGISTRY.read_text())))
    preview=matched_preview(dev,72)
    for data in (rows,dev,second):
        static_metadata(data)
    ex.save(RUN/"protocol.json",dict(code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            cfg=config,config_sha256=ex.sha(CFG),split_sha256=ex.sha(ex.MANIFEST),secondary_sha256=ex.sha(REGISTRY),
            history_ns=2,horizon_ns=16,arms=ARMS,parents=ex.sha(SOURCE/"protocol.json"),
            sampling_seed=26113603,training_indexes=chosen.tolist()))
    context=mp.get_context("fork")
    jobs=[context.Process(target=worker,args=(seed,f"cuda:{i}",config,old,rows,preview,dev,second))
          for i,seed in enumerate(config["seeds"])]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join()
    if any(job.exitcode!=0 for job in jobs):
        raise RuntimeError(f"Fit exit codes: {[job.exitcode for job in jobs]}")


if __name__=="__main__":
    main()
