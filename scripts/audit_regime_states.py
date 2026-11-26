"""Check that emitted states realize draws from the inferred initial-state mixture."""

import argparse
from collections import defaultdict
import json
import time

import numpy as np
import torch

from prism.regime_rollout import RegimeRollout, first_dwell, longest_dwell
from scripts import run_atom_alignment as ex
from scripts.refine_atom_alignment import static_metadata
from scripts.train_regime_rollout import (ALL, RESULT, RUN, GeometryModel, decode, fitted_geometry,
                                         matched_preview, rollout_batch, state_truth)
from scripts.train_relational_rollout import STORE


@torch.inference_mode()
def inspect(model, net, stats, cases, device, seed, cfg):
    rng = torch.Generator(device=device).manual_seed(seed+279)
    metrics=defaultdict(list)
    contact = defaultdict(list)
    for step in range(0,len(cases),cfg["batch_size"]):
        selected=cases[step:step+cfg["batch_size"]]
        hist,task,temp,t,_,_=rollout_batch(net,selected,device,with_target=False)
        draws=cfg["validation_draws"]
        weights=model.components(hist,task,temp,t)[0].softmax(-1)
        regime=torch.multinomial(weights,draws,replacement=True,generator=rng)
        noise=torch.randn((len(selected),draws,16,model.dimension,2),device=device,generator=rng)
        future=model(hist,task,temp,16,draws,regime=regime,noise=noise,origin=t)
        paths=decode(torch.cat((hist[:,None,-1:].expand(-1,draws,-1,-1),future),2),stats,task)
        assigned=regime>0
        flat=paths.flatten(0,1)
        repeat=task.repeat_interleave(draws)
        starts=first_dwell(flat,repeat).reshape_as(regime)
        duration=longest_dwell(flat,repeat).reshape_as(regime)
        truth=state_truth(selected,(0,*ALL),device)
        true_start=first_dwell(truth,task)
        true_duration=longest_dwell(truth,task)
        anchored = paths.clone()
        anchored[:, :, 0, 0] = truth[:, 0, 0, None]
        anchored_events = first_dwell(anchored.flatten(0,1),repeat).reshape_as(regime) > 0
        for k,q in enumerate(task.tolist()):
            if q == 5:
                target = float(true_start[k] > 0)
                origin_diff = float((paths[k,0,0,0] < .8) != (truth[k,0,0] < .8))
                predicted = float((starts[k] > 0).float().mean())
                oracle = float(anchored_events[k].float().mean())
                contact[selected[k][0].protein].append([origin_diff,predicted,oracle,
                                                        (predicted-target)**2,(oracle-target)**2])
            if q not in ex.CONT:
                metrics[q].append(dict(counts=[int(assigned[k].sum()),int(((starts[k]>0)&assigned[k]).sum()),
                    int((~assigned[k]).sum()),int(((starts[k]>0)&~assigned[k]).sum())],
                    actual=[int(true_start[k]),int(true_duration[k])],generated_starts=starts[k].tolist(),
                    generated_durations=duration[k].tolist()))
    result={}
    for q,items in metrics.items():
        counts=np.sum([m["counts"] for m in items],axis=0)
        gold=np.asarray([m["actual"] for m in items])
        starts=np.asarray([m["generated_starts"] for m in items])
        d=np.asarray([m["generated_durations"] for m in items])
        result[q]=dict(windows=len(items),counts=counts.tolist(), observed_events=int((gold[:,0]>0).sum()),
           generated_events=int((starts>0).sum()), generated_start_mean=float(starts[starts>0].mean()) if (starts>0).any() else None,
           mean_observed_duration=float(gold[gold[:,0]>0,1].mean()) if (gold[:,0]>0).any() else None,
           mean_generated_duration=float(d[d>0].mean()) if (d>0).any() else None)
    result["contact_origin_diagnostic"] = {
        "order":["wrong_t0_fraction","forecast_event_rate","diagnostic_event_rate",
                 "forecast_brier","diagnostic_brier"],
        "values":np.mean([np.mean(values,axis=0) for values in contact.values()],axis=0).tolist(),
        "scope":"retrospective diagnostic substituting measured t0 only during readout"
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms",nargs="+",choices=("utility","incumbent"))
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    torch.set_num_threads(2)
    p=json.loads((RUN/"protocol.json").read_text())
    old=json.loads((STORE/"protocol.json").read_text())
    if p["train_split"]!=ex.sha(ex.MANIFEST):
        raise ValueError("Expected frozen development split")
    cfg=p["config"]
    device=args.device
    rows=matched_preview(ex.cases(ex.read("validation",[ex.CFG["validation_replica"]])),cfg["validation_per_task"])
    static_metadata(rows)
    out={}
    start=time.monotonic()
    for arm in args.arms or p["arms"]:
        for seed in cfg["seeds"]:
            if arm=="incumbent":
                net,stats=fitted_geometry(seed,"free",old["config"],device)
            else:
                path=RUN/f"geometry_utility_{seed}.pt"
                fit=torch.load(path,weights_only=True,map_location=device)
                net=GeometryModel(old["config"]).to(device)
                net.load_state_dict(fit["model"])
                stats=fit["stats"]
            dyn_path=RUN/f"dynamics_{arm}_{seed}.pt"
            model=RegimeRollout(old["config"]["coordinates"]).to(device)
            model.load_state_dict(torch.load(dyn_path,weights_only=True,map_location=device)["model"])
            key=f"{arm}_{seed}"
            out[key]=inspect(model.eval(),net.eval(),stats,rows,device,seed,cfg)
            print(key,flush=True)
    suffix = "_" + "_".join(args.arms) if args.arms else ""
    ex.save(RESULT/f"dwell_audit{suffix}.json",dict(observation="measured and generated sampled trajectories",
                 count_order=["event_mode","event_mode_reaches_event","none_mode","none_mode_reaches_event"],
                 horizons_ns=[1,16],results=out,seconds=time.monotonic()-start))


if __name__=="__main__":
    main()
