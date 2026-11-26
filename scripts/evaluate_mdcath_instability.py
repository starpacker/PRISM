"""Score frozen mdCATH forecasters on independent R4, by physical lead time."""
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
from prism.instability_model import InstabilityModel, RiskModel
from scripts.audit_data import dump
from scripts.train_mdcath_instability import baseline_features, protocol


def load_fitted(folder, cfg, registry):
    fit = json.loads((folder/"fit.json").read_bytes())
    if fit["registry_sha256"]!=registry:
        raise ValueError("checkpoint belongs to a different frozen split")
    models = {}
    for name, meta in fit["fits"].items():
        path = folder/f"{name}.pt"
        if sha256(path.read_bytes()).hexdigest()!=meta["sha256"]:
            raise ValueError(f"checkpoint hash mismatch: {name}")
        mode,_ = name.rsplit("_",1)
        model_class = RiskModel if mode.startswith("risk_") else InstabilityModel
        mdl = model_class(cfg["groups"],cfg["slots"],mode)
        mdl.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        models[name] = mdl.eval()
    path = folder/"direct.joblib"
    if sha256(path.read_bytes()).hexdigest()!=fit["direct_hash"]:
        raise ValueError("direct baseline hash mismatch")
    return fit,models,joblib.load(path)


def eligible_cases(traces,cfg):
    cases = []
    for trace in traces:
        for end in cfg["reference_starts_ns"]:
            h = cfg["history_frames"]
            if len(trace.labels)<=end or end<h-1:
                continue
            cases.append((trace,end))
    return cases


def inputs(cases,h,query):
    return (
        torch.from_numpy(np.stack([r.features[t-h+1:t+1] for r,t in cases])),
        torch.from_numpy(np.stack([r.static for r,_ in cases])),
        torch.tensor([(r.temperature-320)/130 for r,_ in cases],dtype=torch.float32),
        torch.full((len(cases),),query,dtype=torch.long),
    )


def crps(samples, target):
    obs = np.abs(samples-target).mean()
    return float(obs-.5*np.abs(samples[:,None]-samples[None,:]).mean())


@torch.no_grad()
def forecast(model,cases,query,cfg,*,memory_off=False,freeze_event_path=False,
             mask_task=False,swap_task=False):
    want = max(cfg["horizons_ns"])
    h,draws,slots = cfg["history_frames"],cfg["draws"],cfg["slots"]
    rng = torch.Generator().manual_seed(cfg["seed"]+query+709)
    outputs, supports, risks = [], [], []
    for offset in range(0,len(cases),12):
        batch = cases[offset:offset+12]
        x,ref,temp,tasks = inputs(batch,h,query)
        base = [v.repeat_interleave(draws,0) for v in (x,ref,temp,tasks)]
        noise = torch.randn((len(batch)*draws,want,slots),generator=rng)
        if isinstance(model,RiskModel) and query==3:
            origin = torch.tensor([end for _,end in batch],dtype=x.dtype).repeat_interleave(draws)
            pred,attention,p = model.predict_risk(*base,noise,origin,cfg["dwell_frames"],
                                                   memory_off=memory_off,freeze_event_path=freeze_event_path,
                                                   mask_task=mask_task,swap_task=swap_task)
            risks.extend(p.numpy().reshape(len(batch),draws,want))
        else:
            pred,attention = model.predict(*base,noise,memory_off=memory_off)
        outputs.extend(pred.numpy().reshape(len(batch),draws,want))
        supports.extend(attention[::draws].numpy())
    return outputs,supports,risks


def direct_predictions(baselines,cases,cfg):
    result = {}
    for horizon, entries in baselines.items():
        result[horizon] = {}
        for name in ("coordinate_direct","observable_direct"):
            x = np.stack([baseline_features(r,t,cfg["history_frames"],privileged=name=="observable_direct")
                          for r,t in cases])
            result[horizon][name] = entries[name].predict_proba(x)[:,1]
        result[horizon]["fit_prior"] = np.full(len(cases),entries["prior"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fold",choices=("validation","test","replica"),required=True)
    args = p.parse_args()
    torch.set_num_threads(3)
    cohort,cfg,root,digest = protocol()
    folder = Path("runs/mdcath_instability")
    fit,models,baselines = load_fitted(folder,cfg,digest)
    target = cohort["train"][64:88] if args.fold=="replica" else cohort[args.fold]
    traces = load_dataset(root,target,cfg["temperatures"],[4],cfg["frames"],cfg["groups"])
    cases = eligible_cases(traces,cfg)
    direct = direct_predictions(baselines,cases,cfg)
    metrics, interpret = [], []
    costs = {}
    model_definitions = [(name,model,False,False) for name,model in models.items()]
    first_model = f"conditioned_{cfg['seed']}"
    primary = f"risk_conditioned_{cfg['seed']}" if fit.get("event_readout") else first_model
    model_definitions.append(("memory_disabled", models[first_model],True,False))
    if primary != first_model:
        model_definitions.extend([
            ("risk_memory_disabled",models[primary],True,False),
            ("risk_frozen_path",models[primary],False,True),
        ])
    for query, task in enumerate(TASKS):
        estimates, risks = {}, {}
        for name,model,off,frozen in model_definitions:
            if frozen and query!=3:
                continue
            start = time.perf_counter()
            estimates[name],attention,risks[name] = forecast(model,cases,query,cfg,memory_off=off,freeze_event_path=frozen)
            costs[f"{task}:{name}"] = time.perf_counter()-start
            if name==primary:
                for (trace,end),weight in zip(cases,attention,strict=True):
                    if end==cfg["reference_starts_ns"][0]:
                        interpret.append({"protein":trace.name,"T":trace.temperature,"task":task,
                                          "weight":weight.tolist()})
        for index,(trace,end) in enumerate(cases):
            for h in cfg["horizons_ns"]:
                if end+h>=len(trace.labels):
                    continue
                base = {"protein":trace.name,"T":trace.temperature,"replica":trace.replica,
                        "start_ns":end,"horizon_ns":h,"task":task}
                y = trace.labels[:,query]
                if not np.isfinite(y[end:end+h+1]).all():
                    continue
                if query==3:
                    eligible,hit = event_outcome(y,end,h,cfg["threshold"],cfg["dwell_frames"])
                    if not eligible:
                        continue
                    base["hit"] = bool(hit)
                base["target_endpoint"] = float(y[end+h])
                for name,output in estimates.items():
                    paths = output[index][:,:h]
                    if not np.isfinite(paths).all():
                        metrics.append({**base,"model":name,"failed":True})
                        continue
                    row = {**base,"model":name,"failed":False,
                           "forecast_endpoint_mean":float(paths[:,-1].mean()),
                           "endpoint_crps":crps(paths[:,-1],y[end+h])}
                    if query==3:
                        visits = np.lib.stride_tricks.sliding_window_view(
                            paths>=cfg["threshold"],cfg["dwell_frames"],axis=-1).all(-1)
                        row["event_probability"] = (float(risks[name][index][:,h-1].mean())
                                                    if risks[name] else float(visits.any(-1).mean()))
                    metrics.append(row)
                metrics.append({**base,"model":"persistence","failed":False,
                                "event_probability":0. if query==3 else None,
                                "forecast_endpoint_mean":float(y[end]),
                                "endpoint_crps":float(abs(y[end+h]-y[end]))})
                if query==3:
                    for name,value in direct[h].items():
                        metrics.append({**base,"model":name,"failed":False,
                                        "event_probability":float(value[index])})
        print(args.fold,task,len(metrics),flush=True)
    availability = [{"system":r.name,"T":r.temperature,"replica":r.replica,"frames":len(r.labels),
                     "available":{str(t):[h for h in cfg["horizons_ns"] if t+h<len(r.labels)]
                                  for t in cfg["reference_starts_ns"]}} for r in traces]
    dump(folder/f"{args.fold}.json",{
        "fold":args.fold,"code_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        "reference_availability":availability,"fit":fit,"metrics":metrics,"projection":interpret,"seconds":costs,
        "state_cost":{"GLE_coordinate_scalars":cfg["slots"],"GLE_auxiliary_scalars":2*cfg["slots"],
                      "risk_readout_origin_and_motion_scalars":2*cfg["slots"],
                      "Markov_scalars":cfg["slots"],"history_frames":cfg["history_frames"]}})


if __name__=="__main__":
    main()
