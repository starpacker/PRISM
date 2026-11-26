"""Hard-event replay of a locked relational checkpoint on development trajectories."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch

from prism.relational_rollout import CoupledGLE
from scripts import run_atom_alignment as ex
from scripts.train_relational_rollout import (GeometryModel, MODES, RESULT, STORE, geometry_batch,
                                             selected_future)


def hard_readout(observable, task):
    """Score the registered 16 ns labels from exactly the generated path."""
    origin = observable[:, :, 0, :1]
    future = observable[:, :, 1:]
    value = future[..., 0]
    rising = value >= .25
    change = (origin < .8) != (value < .8)
    valid = torch.where((task == 5)[:, None, None], change, rising)
    valid = torch.where((task == 9)[:, None, None], ~valid, valid)
    event = valid.unfold(-1, 3, 1).all(-1).any(-1)
    ordered = (future >= .25).transpose(-2, -1).unfold(-1, 3, 1).all(-1)
    end = ordered.shape[-1]
    ticks = torch.arange(end,device=observable.device)
    a,b = torch.where(ordered,ticks,end).amin(-1).unbind(-1)
    event = torch.where((task == 8)[:, None], a < b, event)
    continuous = torch.isin(task,task.new_tensor(ex.CONT))
    return torch.where(continuous[:, None], value[..., -1], event.to(value.dtype))


def load_fit(name, seed, cfg, device):
    keys = [f"{kind}_{name}_{seed}" for kind in ("geometry","dynamics")]
    loaded = []
    for key in keys:
        path = STORE / f"{key}.pt"
        fit = json.loads(path.with_suffix(".json").read_text())
        if ex.sha(path) != fit["sha256"]:
            raise ValueError(f"Checkpoint differs from training output: {path}")
        loaded.append(torch.load(path, map_location=device, weights_only=True))
    geom, states = loaded
    encoder = GeometryModel(cfg).to(device).eval()
    encoder.load_state_dict(geom["model"])
    modules = {m:CoupledGLE(cfg["coordinates"],m).to(device).eval() for m in MODES}
    for m, model in modules.items():
        model.load_state_dict(states["models"][m])
    return encoder, modules, geom["stats"], states["zscale"]


@torch.inference_mode()
def evaluate(name, seed, cfg, device, rows):
    net, models, stats, scale = load_fit(name,seed,cfg,device)
    shifts = np.array(cfg["latent_leads"])
    rng = torch.Generator(device=device).manual_seed(seed + 17)
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    start=time.monotonic()
    examples = {}
    path = RESULT / f"hard_{name}_{seed}.jsonl.gz"
    with gzip.open(path,"wt") as out:
        for pos in range(0,len(rows),cfg["batch_size"]):
            part = rows[pos:pos+cfg["batch_size"]]
            inputs,meta,z,index = geometry_batch(net,part,device,name)
            task,temp=inputs[4:]
            future=selected_future(net,part,inputs,meta,index,shifts,device)
            noise=torch.randn((len(part),cfg["val_draws"],16,cfg["coordinates"],2),device=device,generator=rng)
            generated={m:model(z,task,temp,16,cfg["val_draws"],noise=noise) for m,model in models.items()}
            generated["persistent"]=z[:,None,-1:].expand(-1,1,16,-1)
            generated["coupled_no_init"]=models["coupled"](z,task,temp,16,cfg["val_draws"],noise=noise,zero_aux=True)
            for m, paths in generated.items():
                origin=z[:,None,-1:].expand(-1,paths.shape[1],-1,-1)
                read=net.read(torch.cat((origin,paths),2),task)*stats[task,None,None,1]+stats[task,None,None,0]
                predictions=hard_readout(read,task).cpu().numpy()
                if m == "coupled":
                    for i, (trace, query, t, _) in enumerate(part):
                        if query.task not in examples:
                            index_ids = index[i].tolist()
                            examples[query.task] = dict(protein=trace.protein, replica=trace.replica, temp=trace.temp,
                                query=query.key, origin=t, atom_indices=index_ids,
                                atom_labels=[[trace.atom_labels[a] if a >= 0 else None for a in slot]
                                             for slot in index_ids],
                                latent_history=z[i].tolist(), emitted_latent=paths[i, :4].tolist(),
                                emitted_observable=read[i, :4].tolist())
                score=ex.score(predictions,np.asarray([r[3] for r in part]),task.cpu().numpy())
                error=((paths[:,:,shifts-1].mean(1)-future)/scale).abs().mean(-1).cpu().numpy()
                for i,(tr,q,t,y) in enumerate(part):
                    metric=[float(score[i]),*error[i].tolist()]
                    grouped[m][q.task][tr.protein].append(metric)
                    out.write(json.dumps(dict(query=q.key,task=q.task,protein=tr.protein,temp=tr.temp,
                        replica=tr.replica,origin=t,method=m,score=metric[0],latent_mae=metric[1:],
                        prediction=float(predictions[i].mean()),target=y),allow_nan=False)+"\n")
    metrics={m:{t:{protein:np.mean(values,axis=0).tolist() for protein,values in group.items()}
                for t,group in tasks.items()} for m,tasks in grouped.items()}
    ex.save(RESULT/f"hard_{name}_{seed}.json",dict(seed=seed,support=name,raw_sha256=ex.sha(path),
            seconds=time.monotonic()-start,metrics_by_protein=metrics))
    with gzip.open(RESULT / f"paths_{name}_{seed}.json.gz", "wt") as out:
        json.dump(dict(seed=seed, support=name, history_ns=2, dt_ns=1,
                       examples=examples), out, allow_nan=False)
    print(f"hard {name} {seed}: {len(rows)} cases",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supports", nargs="+", choices=("fixed", "free"))
    parser.add_argument("--device")
    args = parser.parse_args()
    torch.set_num_threads(2)
    protocol=json.loads((STORE/"protocol.json").read_text())
    if protocol["split_sha256"]!=ex.sha(ex.MANIFEST):
        raise ValueError("Data split has changed")
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    rows=ex.cases(ex.read("validation",[ex.CFG["validation_replica"]]))
    for name in args.supports or protocol["supports"]:
        for seed in protocol["config"]["seeds"]:
            evaluate(name,seed,protocol["config"],device,rows)


if __name__=="__main__":
    main()
