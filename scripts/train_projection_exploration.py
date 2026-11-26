"""Compare matched early-search projection curricula on the frozen training data."""
import argparse
from hashlib import sha256
import json
from math import cos, pi
from pathlib import Path
import subprocess
import time
import tomllib

import numpy as np
import torch

from prism.instability_data import load_dataset
from prism.instability_model import RiskModel
from prism.predictive_routing import PredictiveRouter
from scripts.audit_data import dump
from scripts.train_mdcath_event_readout import draw_batch, objective, projection_overlap
from scripts.train_mdcath_instability import protocol


ARMS = ("deterministic", "explore", "explore_overlap")


def exploration_strength(epoch, duration, maximum):
    if epoch>=duration:
        return 0.
    return maximum*(1+cos(pi*epoch/duration))/2


PREDICTIVE_ARMS = ("context", "predictive")


def experiment(predictive=False):
    name="mdcath_predictive_routing" if predictive else "mdcath_projection_exploration"
    raw = Path(f"data/splits/{name}_test.json").read_bytes()
    frozen = json.loads(raw)
    cfg = tomllib.loads(Path(f"configs/{name}.toml").read_text())
    if cfg!=frozen["config"]:
        raise ValueError("exploration schedule changed after cohort freeze")
    return frozen,cfg,sha256(raw).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictive",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(2)
    cohort,cfg,root,digest = protocol()
    frozen,schedule,test_hash = experiment(args.predictive)
    if frozen["parent_sha256"]!=digest:
        raise ValueError("test split no longer matches")
    folder = Path("runs/mdcath_predictive_routing" if args.predictive else "runs/mdcath_projection_exploration")
    folder.mkdir(parents=True,exist_ok=True)
    load_start = time.perf_counter()
    data = load_dataset(root,cohort["train"],cfg["temperatures"],cfg["train_replicas"],cfg["frames"],cfg["groups"])
    fit = {"code_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
           "train_registry_sha256":digest,"test_registry_sha256":test_hash,"config":schedule,
           "traces":len(data),"load_seconds":time.perf_counter()-load_start,"arms":{}}
    print("Loaded",len(data),"training trajectories",flush=True)
    for seed in schedule["seeds"]:
        for arm in PREDICTIVE_ARMS if args.predictive else ARMS:
            start = time.perf_counter()
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            explore_rng = torch.Generator().manual_seed(seed+174)
            model = (PredictiveRouter(cfg["groups"],cfg["slots"]) if args.predictive else
                     RiskModel(cfg["groups"],cfg["slots"],"risk_conditioned"))
            optimizer = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001)
            decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=schedule["epochs"],eta_min=.0004)
            scores = []
            for epoch in range(schedule["epochs"]):
                noise = (0. if arm=="deterministic" else
                         exploration_strength(epoch,schedule["exploration_epochs"],schedule["start_gumbel_scale"]))
                overlap = schedule["overlap_weight"] if arm in ("explore_overlap",*PREDICTIVE_ARMS) else 0.
                teach = schedule["teacher_weight"] if arm=="predictive" else 0.
                losses = []
                for update in range(schedule["updates_per_epoch"]):
                    steps = (8,16,32)[update%3]
                    loss = objective(model,draw_batch(data,cfg,steps,rng),cfg,projection_noise=noise,
                                     generator=explore_rng,overlap_weight=overlap,teacher_weight=teach)
                    if not torch.isfinite(loss):
                        raise ArithmeticError((seed,arm,epoch))
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),4.)
                    optimizer.step()
                    losses.append(float(loss.detach()))
                scores.append({"epoch":epoch+1,"loss":float(np.mean(losses)),"gumbel_scale":noise})
                decay.step()
                if (epoch+1)%10==0:
                    print(arm,seed,epoch+1,round(scores[-1]["loss"],4),flush=True)
            checkpoint = folder/f"{arm}_{seed}.pt"
            torch.save(model.state_dict(),checkpoint)
            fit["arms"][checkpoint.stem] = {"sha256":sha256(checkpoint.read_bytes()).hexdigest(),
                                            "seconds":time.perf_counter()-start,"curve":scores}
            dump(folder/"fit.json",fit)


if __name__=="__main__":
    main()
