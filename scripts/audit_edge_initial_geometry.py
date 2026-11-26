"""Separate the edge geometry prior from supervised same-frame learning."""

import argparse
from collections import defaultdict
import gzip
import json
import math
import time

import numpy as np
import torch

from prism.contact_aware_support import CONTACT_TASKS
from prism.edge_projection import SelectedEdgeGeometry
from scripts import run_atom_alignment as ex
from scripts.audit_edge_projection import encode, restore
from scripts.evaluate_regime_secondary import REGISTRY, read_development
from scripts.refine_atom_alignment import static_metadata
from scripts.train_edge_projection import RESULT, RUN
from scripts.train_relational_rollout import state_truth


def metrics(model,stats,rows,protocol,device):
    with torch.inference_mode():
        observations=encode(model,rows,device,protocol["study"])
        task=observations.task
        predicted=observations.history[...,0]*stats[task,None,1,0]+stats[task,None,0,0]
        truth=state_truth(rows,[-2,-1,0],device)[...,0]
        return torch.stack(((predicted-truth).abs().mean(1),
                            (predicted[:, -1]-truth[:, -1]).abs(),
                            (predicted.diff(dim=1)-truth.diff(dim=1)).abs().mean(1)),dim=-1).cpu().numpy()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fitted",action="store_true")
    parser.add_argument("--slope",type=float)
    args=parser.parse_args()
    if args.slope is not None and (args.fitted or not 5.<=args.slope<=200.):
        parser.error("Slope is only available for initialization in the range 5–200")
    started=time.monotonic()
    protocol=json.loads((RUN/"protocol.json").read_text())
    if ex.sha(REGISTRY)!=protocol["secondary_sha256"]:
        raise ValueError("Changed development registry")
    rows=[r for r in ex.cases(read_development(json.loads(REGISTRY.read_text()))) if r[1].task in CONTACT_TASKS]
    static_metadata(rows)
    torch.set_num_threads(1)
    device="cuda:0"
    dest=RESULT/("fitted_geometry" if args.fitted else "initial_geometry")
    if args.slope is not None:
        dest=dest.with_name(f"{dest.name}_slope{args.slope:g}")
    raw=dest.with_suffix(".jsonl.gz")
    groups=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    names=("history_mae","current_mae","difference_mae")
    with gzip.open(raw,"wt") as stream:
        for seed in protocol["cfg"]["seeds"]:
            parent,stats=restore("source",seed,device)
            if args.fitted:
                arms={name:restore(name,seed,device)[0] for name in ("anchor","edges")}
                measurements={k:metrics(v,stats,rows,protocol,device) for k,v in arms.items()}
            else:
                measurements={"source":metrics(parent,stats,rows,protocol,device)}
                task=torch.arange(10,device=device)
                active=parent.selector.gate(parent.selector.base.prompt(task)).detach().squeeze(-1)>0.
                parent.geometry=SelectedEdgeGeometry(parent.geometry,active,stats,parent.latent_mean,
                    parent.latent_scale,protocol["cfg"]["edge_channels"]).to(device).eval()
                if args.slope is not None:
                    with torch.no_grad():
                        parent.geometry.log_slope.fill_(math.log(args.slope))
                measurements["before_edge_training"]=metrics(parent,stats,rows,protocol,device)
            for arm,value in measurements.items():
                for (tr,q,t,_),metric in zip(rows,value,strict=True):
                    groups[arm][q.task][tr.protein].append(metric)
                    record=dict(seed=seed,arm=arm,protein=tr.protein,temp=tr.temp,replica=tr.replica,
                                task=q.task,query=q.key,origin=t,**dict(zip(names,metric.tolist(),strict=True)))
                    stream.write(json.dumps(record,allow_nan=False)+"\n")
            print(seed,*[(a,[round(float(m[np.array([x[1].task==q for x in rows]),0].mean()),5)
                              for q in CONTACT_TASKS]) for a,m in measurements.items()],flush=True)
    out={arm:{q:dict(zip(names,np.mean([np.mean(v,axis=0) for v in ps.values()],axis=0).tolist(),strict=True))
              for q,ps in by_task.items()} for arm,by_task in groups.items()}
    ex.save(dest.with_suffix(".json"),dict(scope="observed-frame diagnostic",initial_slope=args.slope,
        rows=len(rows),sha256=ex.sha(raw),scores=out,seconds=time.monotonic()-started))


if __name__=="__main__":
    main()
