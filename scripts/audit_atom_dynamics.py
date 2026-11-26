"""Exploratory latent-memory audit, run only after the locked primary evaluation."""

import argparse
import csv
import gzip
import json
import time
from collections import defaultdict

import numpy as np
import torch


HORIZONS = (1, 4, 8, 16)
STARTS = (2, 36, 68)
TEMPERATURE = 413
PROTEIN_LIMIT = 12
BOOTSTRAP_SEED = 192419


@torch.no_grad()
def conditional_means(dynamics, history, temp, leads):
    """Remove identical additive innovations to obtain the fitted conditional means.

    The reference process starts at equilibrium with zero v and m, so its mean
    is exactly the equilibrium parameter for every lead. Running the actual
    fitted generator under common noise eliminates Monte Carlo error from both
    means. Replacing only q[t-2] holds the current q, current v, coupling and
    diffusion coefficients fixed, setting the initial auxiliary m to zero.
    """
    if not dynamics.memory:
        raise ValueError("fitted model must contain auxiliary memory")
    short = history.clone()
    short[:, 0] = history[:, 1]
    equilibrium = dynamics.equilibrium.expand_as(history)
    devices = [history.device.index] if history.device.type == "cuda" else []
    horizon = max(leads)
    args = temp, horizon, 1
    with torch.random.fork_rng(devices=devices):
        noise = dynamics(equilibrium,*args)[:,0] - dynamics.equilibrium
    with torch.random.fork_rng(devices=devices):
        full = dynamics(history,*args)[:,0]
    reduced = dynamics(short,*args)[:,0]
    take = [h-1 for h in leads]
    persistent = history[:,-1,None].expand(-1,len(take),-1)
    return (full-noise)[:,take], (reduced-noise)[:,take], persistent


@torch.no_grad()
def forecast_case(net, inputs, future, leads, metadata):
    xyz, elem, resid, role, task, temp = inputs
    if hasattr(net, "route_scores"):
        reference, names = net._metadata(inputs,metadata.get("reference"),metadata.get("names"))
        index,_ = net._support(inputs,reference,names,None,None,None,0.)
        encoder_args = (elem,resid,role,index,None,reference,names)
    else:
        index,_ = net._select(xyz,elem,resid,role,task,0.)
        encoder_args = (elem,resid,torch.zeros_like(role),index,None)
    history = net.encoder(xyz,*encoder_args,wide=False)
    full,reduced,persistent = conditional_means(net.dynamics,history,temp,leads)
    # Future coordinates enter only this stopped scoring target. Reference
    # landmarks and atom selection are identical to the observed encoder.
    truth = net.encoder(future,*encoder_args,wide=False)
    return dict(full=full, zero_aux=reduced, persistence=persistent, truth=truth,
                indices=index, initial_aux=history[:,-2]-history[:,0])


def task_summary(rows, fold, task, horizon, slot=None):
    """Paired normalized scores: pool starts/slots, normalize per protein/seed,
    average seeds per protein, then weight proteins equally.
    """
    selected = [r for r in rows if r["fold"]==fold and r["task"]==task and
                r["horizon_ns"]==horizon and (slot is None or r["slot"]==slot)]
    cases = {(r["protein"],r["query"],r["time"]):r["target"] for r in selected}
    grouped = defaultdict(list)
    for r in selected:
        grouped[r["protein"],r["seed"]].append([r["full_mae"],r["zero_aux_mae"],r["persistence_mae"]])
    protein = defaultdict(list)
    zero_denominators = 0
    for (p,_),errors in grouped.items():
        full,off,base = np.mean(errors,axis=0)
        if base == 0:
            zero_denominators += 1
        else:
            protein[p].append([full/base,off/base,(full-off)/base,(full-base)/base])
    aggregate = dict(task=task,horizon_ns=horizon,slot=slot,cases=len(cases),
                     proteins=len({p for p,_,_ in cases}),protein_seed_pairs=len(grouped),
                     proteins_with_relative_score=len(protein),zero_persistence_denominators=zero_denominators,
                     positive_cases=(int(sum(cases.values())) if task in (3,5,6,7,8,9) else None))
    keys = ("full_relative_persistence","zero_aux_relative_persistence","paired_full_minus_zero_aux",
            "paired_full_minus_persistence")
    if not protein:
        aggregate.update({key:None for key in keys})
        aggregate["paired_full_minus_zero_aux_q95"] = None
        aggregate["paired_full_minus_persistence_q95"] = None
        return aggregate
    per_protein = np.stack([np.mean(protein[p],axis=0) for p in sorted(protein)])
    aggregate.update(zip(keys,map(float,per_protein.mean(0)),strict=True))
    for column,key in ((2,"paired_full_minus_zero_aux_q95"),(3,"paired_full_minus_persistence_q95")):
        if len(per_protein)<2:
            aggregate[key] = None
        else:
            rng = np.random.default_rng(BOOTSTRAP_SEED)
            sample = rng.choice(per_protein[:,column],size=(2000,len(per_protein)),replace=True).mean(1)
            aggregate[key] = np.quantile(sample,[.025,.975]).tolist()
    return aggregate


def cohort(traces):
    from prism.atom_data import targets
    selected,counts = [],{q:dict(registered_queries=0,origins_with_query=0,
                                 origins_with_full_xyz=0,eligible=0) for q in range(10)}
    for tr in traces:
        allowed = sorted((q for q in tr.queries if not q.heldout and not q.composition_holdout),
                         key=lambda q:q.key)
        for task in range(10):
            q = next((q for q in allowed if q.task==task),None)
            if q is None:
                continue
            counts[task]["registered_queries"] += 1
            for origin in STARTS:
                counts[task]["origins_with_query"] += 1
                if origin+max(HORIZONS) >= len(tr.xyz):
                    continue
                counts[task]["origins_with_full_xyz"] += 1
                eligible,y = targets(tr,q,origin,max(HORIZONS))
                if eligible:
                    selected.append((tr,q,origin,float(y)))
                    counts[task]["eligible"] += 1
    return selected,counts


def main(device):
    from prism.atom_data import TASKS,load_traces
    from scripts import run_atom_alignment as ex
    from scripts.interpret_atom_alignment import chosen_model,read_completed
    from scripts.refine_atom_alignment import extras,static_metadata
    # This check precedes all access to evaluated trajectory coordinates.
    lock,registry = read_completed(ex.ART,ex.RESULT,ex.MANIFEST)
    if not (ex.RESULT/"scores.csv.gz").is_file():
        raise FileNotFoundError("Primary scored rows are required")
    start = time.monotonic()
    torch.set_num_threads(2)
    fields = "fold protein cluster replica temperature time query task seed horizon_ns slot target indices initial_aux_abs full_mae zero_aux_mae persistence_mae aux_shift".split()
    out_rows = ex.RESULT/"dynamics_diagnostic_rows.csv.gz"
    pending = out_rows.with_suffix(".tmp.gz")
    stats = dict(temperature_k=TEMPERATURE,origins_ns=STARTS,horizons_ns=HORIZONS,seeds=ex.CFG["seeds"],
                 max_first_manifest_proteins_per_fold=PROTEIN_LIMIT,
                 protocol="First lexicographically sorted registered seen query of each task before checking eligibility. Same 16 ns eligibility rules as the main score. All leads use those same cases.",
                 estimand="Absolute errors in learned q vs the same frozen encoder on selected future atoms. Ratios pool slots and starts by protein and fitted seed, then average seed ratios per protein, then average proteins equally. Negative paired full-minus-zero-aux favors the observed older increment. Intervals resample proteins; each protein retains its seeds, starts and slots.",
                 zero_aux="Set q[t-2] to q[t-1] after independent-frame projection, keeping q[t] and v[t] identical; auxiliary coupling and noise continue. Shared innovations cancel using a third equilibrium-origin rollout of the same linear additive-noise generator.",
                 tasks=dict(enumerate(TASKS)),split_sha256=ex.sha(ex.MANIFEST),
                 bootstrap_seed=BOOTSTRAP_SEED,bootstrap_replicates=2000,device=str(device),folds={})
    records = []
    models = {}
    for seed in ex.CFG["seeds"]:
        model,family,sha = chosen_model(ex.ART,lock,seed)
        models[seed] = model.to(device),family,sha
    stats["fits"] = {seed:dict(family=m[1],sha256=m[2]) for seed,m in models.items()}
    with gzip.open(pending,"wt",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for fold in ("replica","unseen_protein"):
            manifest = registry["folds"][fold][:PROTEIN_LIMIT]
            rep = ex.CFG["test_replica"]
            ids = [m["system"] for m in manifest]
            cluster = {m["system"]:m["cluster"] for m in manifest}
            traces = load_traces(ex.ROOT,manifest,[TEMPERATURE],[rep],frames=max(STARTS)+max(HORIZONS)+1)
            rows,counts = cohort(traces)
            if any(family=="rich" for _,family,_ in models.values()):
                static_metadata(rows)
            for seed,(net,family,_) in models.items():
                torch.manual_seed(seed+489)
                for i in range(0,len(rows),ex.CFG["batch_size"]):
                    part = rows[i:i+ex.CFG["batch_size"]]
                    inputs = ex.batch(part,device)
                    meta = extras(part,device) if family=="rich" else {}
                    future = np.zeros((len(part),len(HORIZONS),inputs[0].shape[2],3),np.float32)
                    for b,(tr,_,t,_) in enumerate(part):
                        future[b,:,:len(tr.elem)] = tr.xyz[[t+h for h in HORIZONS]]
                    out = forecast_case(net,inputs,torch.from_numpy(future).to(device),HORIZONS,meta)
                    s = net.slots
                    errors = [(out[k]-out["truth"]).abs().unflatten(-1,(s,2)).mean(-1)
                              for k in ("full","zero_aux","persistence")]
                    errors.append((out["full"]-out["zero_aux"]).abs().unflatten(-1,(s,2)).mean(-1))
                    numbers = torch.stack(errors,dim=-1).cpu().tolist()
                    aux = out["initial_aux"].abs().unflatten(-1,(s,2)).mean(-1).cpu().tolist()
                    indices = out["indices"].cpu().tolist()
                    if not np.isfinite(numbers).all():
                        raise ValueError(f"Nonfinite diagnostic prediction on {fold} batch {i}")
                    for b,(tr,q,t,y) in enumerate(part):
                        for step,horizon in enumerate(HORIZONS):
                            for slot in range(s):
                                a,z,p,shift = numbers[b][step][slot]
                                row = dict(fold=fold,protein=tr.protein,cluster=cluster[tr.protein],
                                           replica=rep,temperature=TEMPERATURE,time=t,task=q.task,query=q.key,
                                           seed=seed,horizon_ns=horizon,slot=slot,target=y,
                                           indices=json.dumps(indices[b][slot],separators=(",",":")),
                                           initial_aux_abs=aux[b][slot],full_mae=a,zero_aux_mae=z,
                                           persistence_mae=p,aux_shift=shift)
                                writer.writerow(row)
                                records.append(row)
            stats["folds"][fold] = dict(protein_ids=ids,replica=rep,coverage=counts,
                tasks=[task_summary(records,fold,task,h) for task in range(10) for h in HORIZONS],
                slots=[task_summary(records,fold,task,h,j) for task in range(10) for h in HORIZONS
                       for j in range(next(iter(models.values()))[0].slots)])
    pending.replace(out_rows)
    stats.update(seconds=time.monotonic()-start,raw_rows=len(records),raw_sha256=ex.sha(out_rows))
    ex.save(ex.RESULT/"dynamics_diagnostic.json",stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cpu")
    main(torch.device(parser.parse_args().device))
