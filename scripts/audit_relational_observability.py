"""Diagnostic readout of measured future coordinates with an origin-fixed support."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts import run_atom_alignment as ex
from scripts.evaluate_relational_rollout import hard_readout
from scripts.train_regime_rollout import ALL, RESULT, fitted_geometry
from scripts.train_relational_rollout import STORE, geometry_batch, selected_future, state_truth


@torch.inference_mode()
def assess(net, stats, rows, support, device):
    summaries=defaultdict(list)
    begin=time.monotonic()
    for i in range(0,len(rows),10):
        part=rows[i:i+10]
        inputs,meta,z,index=geometry_batch(net,part,device,support)
        task=inputs[4]
        future=selected_future(net,part,inputs,meta,index,ALL,device)
        measured=state_truth(part,(0,*ALL),device)
        replay=net.read(torch.cat((z[:,-1:],future),1),task)*stats[task,None,1]+stats[task,None,0]
        expected=hard_readout(measured[:,None],task)[:,0]
        got=hard_readout(replay[:,None],task)[:,0]
        err=(replay[:,1:]-measured[:,1:]).abs().mean((1,2))
        for j,q in enumerate(task.tolist()):
            summaries[q].append((float(expected[j]),float(got[j]),float(err[j])))
    results={}
    for q,items in summaries.items():
        gold,decoded,mae=np.asarray(items).T
        results[q]=dict(cases=len(items),path_mae=float(mae.mean()))
        if q not in ex.CONT:
            results[q].update(positives=int(gold.sum()),called=int(decoded.sum()),
                              matched=int(((gold==1)&(decoded==1)).sum()))
    return results,time.monotonic()-begin


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    torch.set_num_threads(2)
    p=json.loads((STORE/"protocol.json").read_text())
    if p["split_sha256"]!=ex.sha(ex.MANIFEST):
        raise ValueError("Development split mismatch")
    rows=ex.cases(ex.read("validation",[ex.CFG["validation_replica"]]))
    models={}
    for support in ("fixed","free"):
        for seed in p["config"]["seeds"]:
            net,stats=fitted_geometry(seed,support,p["config"],args.device)
            result,seconds=assess(net.eval(),stats,rows,support,args.device)
            models[f"{support}_{seed}"]=dict(result=result,seconds=seconds)
            print(support,seed,{q:(result[q]["positives"],result[q]["called"],result[q]["matched"])
                                for q in (3,5,6,7,8,9)},flush=True)
    RESULT.mkdir(parents=True,exist_ok=True)
    ex.save(RESULT/"retrospective_observability.json",dict(rows=len(rows),models=models,
        protocol="diagnostic replay of measured future only; support chosen at origin; not a forecast score"))


if __name__=="__main__":
    main()
