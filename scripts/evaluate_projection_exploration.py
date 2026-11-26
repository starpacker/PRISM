"""Evaluate search curricula without access to future data in the projector or GLE."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

import joblib
import numpy as np
import torch

from prism.instability_data import TASKS, event_outcome, load_dataset
from prism.instability_model import RiskModel
from prism.predictive_routing import PredictiveRouter
from scripts.audit_data import dump
from scripts.evaluate_mdcath_instability import crps, direct_predictions, forecast
from scripts.train_mdcath_instability import protocol
from scripts.train_projection_exploration import ARMS, PREDICTIVE_ARMS, experiment


def load_models(folder,schedule,train_hash,test_hash,cfg,*,predictive=False):
    fit = json.loads((folder/"fit.json").read_bytes())
    expected = {f"{arm}_{seed}" for seed in schedule["seeds"] for arm in (PREDICTIVE_ARMS if predictive else ARMS)}
    if (set(fit["arms"])!=expected or fit["train_registry_sha256"]!=train_hash
            or fit["test_registry_sha256"]!=test_hash):
        raise ValueError("missing fit or registry mismatch")
    models = {}
    for name,meta in fit["arms"].items():
        path=folder/f"{name}.pt"
        if sha256(path.read_bytes()).hexdigest()!=meta["sha256"]:
            raise ValueError(f"model changed: {name}")
        model=(PredictiveRouter(cfg["groups"],cfg["slots"]) if predictive else
               RiskModel(cfg["groups"],cfg["slots"],"risk_conditioned"))
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        models[name]=model.eval()
    return fit,models


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold",choices=("validation","test","replica"),required=True)
    parser.add_argument("--predictive",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(3)
    cohort,cfg,root,train_hash=protocol()
    frozen,schedule,test_hash=experiment(args.predictive)
    folder=Path("runs/mdcath_predictive_routing" if args.predictive else "runs/mdcath_projection_exploration")
    fit,models=load_models(folder,schedule,train_hash,test_hash,cfg,predictive=args.predictive)
    if args.predictive:
        _,old_schedule,old_hash=experiment()
        controls_fit,prior=load_models(Path("artifacts/mdcath_projection_exploration"),old_schedule,train_hash,old_hash,cfg)
        fit["reference_checkpoints"]={name:controls_fit["arms"][name]["sha256"]
                                      for name in prior if name.startswith("deterministic_")}
        models.update({name:model for name,model in prior.items() if name in fit["reference_checkpoints"]})
    direct_folder=Path("artifacts/mdcath_instability")
    direct_info=json.loads((direct_folder/"fit.json").read_bytes())
    direct_path=direct_folder/"direct.joblib"
    if direct_info["registry_sha256"]!=train_hash or sha256(direct_path.read_bytes()).hexdigest()!=direct_info["direct_hash"]:
        raise ValueError("direct control used incompatible data")
    direct=joblib.load(direct_path)
    domains=(frozen["test"] if args.fold=="test" else
             cohort["train"][64:88] if args.fold=="replica" else cohort["validation"])
    traces=load_dataset(root,domains,cfg["temperatures"],[4],cfg["frames"],cfg["groups"])
    origin=cfg["history_frames"]-1
    cases=[(t,origin) for t in traces if len(t.labels)>origin]
    controls=direct_predictions(direct,cases,cfg)
    results,support,costs=[],[],{}
    for index,task in enumerate(TASKS):
        variants=[(k,m,False,False) for k,m in models.items()]
        if task=="instability":
            variants.extend((f"{k}@{name}",m,mask,swap) for k,m in models.items()
                            for name,mask,swap in (("mask",True,False),("swap",False,True)))
        all_predictions={}
        for key,model,mask,swap in variants:
            start=time.perf_counter()
            samples,weights,risks=forecast(model,cases,index,cfg,mask_task=mask,swap_task=swap)
            costs[f"{task}:{key}"]=time.perf_counter()-start
            if not mask and not swap:
                for (trace,_),p in zip(cases,weights,strict=True):
                    support.append({"system":trace.name,"T":trace.temperature,"task":task,
                                    "model":key,"weights":p.tolist()})
            all_predictions[key]=(samples,risks)
        for i,(trace,end) in enumerate(cases):
            values=trace.labels[:,index]
            for horizon in cfg["horizons_ns"]:
                if len(values)<=end+horizon or not np.isfinite(values[end:end+horizon+1]).all():
                    continue
                row={"system":trace.name,"T":trace.temperature,"task":task,"forecast_ns":horizon,"replica":trace.replica}
                if task=="instability":
                    eligible,hit=event_outcome(values,end,horizon,cfg["threshold"],cfg["dwell_frames"])
                    if not eligible:
                        continue
                    row["hit"]=bool(hit)
                row["endpoint"]=float(values[end+horizon])
                for model,(samples,risks) in all_predictions.items():
                    endpoint=samples[i][:,horizon-1]
                    if not np.isfinite(endpoint).all() or (risks and not np.isfinite(risks[i][:,horizon-1]).all()):
                        results.append({**row,"model":model,"failed":True})
                        continue
                    p=float(risks[i][:,horizon-1].mean()) if risks else None
                    results.append({**row,"model":model,"failed":False,"probability":p,
                                    "crps":crps(endpoint,row["endpoint"])})
                if task=="instability":
                    for model,x in controls[horizon].items():
                        results.append({**row,"model":model,"failed":False,"probability":float(x[i])})
        print(args.fold,task,len(results),flush=True)
    dump(folder/f"{args.fold}.json",{"fit":fit,"fold":args.fold,"reference_domains":len(domains),
                                    "reference_traces":len(traces),"all_rows":results,"support":support,
                                    "forecast_seconds":costs,
                                    "eval_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()})


if __name__=="__main__":
    main()
