"""Replay historical long-history control fits and independently recover mdCATH native test statistics."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from prism import data
from prism.v2.benchmark import benchmark_case
from prism.v2.benchmark_scores import score_paths
from prism.v2.dynamics import TokenDynamics,generate_batch
from prism.v2.streaming_memory import StreamingMemory
from scripts import v2_benchmark_memory as mem
from scripts.v2_benchmark_task_coverage import _write
from scripts.v2_mdcath_t07_unseen_expansion import coverage as admin, registered_groups
from scripts.v2_replay_benchmark import frozen_seed,task_for
from scripts.v2_replay_t03_taskspec import digest,json_file
from scripts.v2_run_mdcath_neural_transfer import collect_md,identity,load_config
from scripts.v2_transfer_neural_mdcath import DEST,SEEDS,ORIGINS


def native_source(args):
    r,fam,pr=args
    path=Path(r["path"])
    rep=data.inspect_mdcath(path,320,r["replica"])
    mass=data.atom_metadata(rep)[0] if fam=="T11" else None
    with h5py.File(path,"r") as f:
        g=data.md_group(f)
        ca=np.flatnonzero([s[12:16].strip()=="CA" for s in data.mdcath_pdb_records(g)])
        coords=g["320"][str(r["replica"])]["coords"][:251]
    # Use the same original float32 nm storage conversion, and a separate central second moment.
    xyz=(coords/10.).astype(float)
    if fam=="T11":
        v=xyz-xyz[:,:1,:]
        w=mass/mass.sum()
        first=np.sum(v*w[None,:,None],axis=1)
        second=np.sum(w[None,:]*np.sum(v*v,axis=2),axis=1)
        series=[np.sqrt(second-np.sum(first**2,axis=1))]
    else:
        series=[]
        for frac in pr["observable"]["target_pair_fractions"]:
            a,b=(ca[(len(ca)-1)*i//j] for i,j in frac)
            d=xyz[:,a]-xyz[:,b]
            series.append(np.sqrt((d*d).sum(axis=1)))
    return fam,r,series


def make_training(traces,hbase,hfit):
    xs,ys=[],[]
    for v in traces:
        steps=np.arange(hbase,len(v))
        xs.append(v[steps[:,None]+np.arange(-hfit,0)][...,None])
        ys.append(v[steps,None,None])
    return np.concatenate(xs),np.concatenate(ys)


def main():
    start=perf_counter()
    cfg=load_config()
    prefix=json_file(DEST/"prefixes.json")["rows"]
    batches=defaultdict(list)
    for r in prefix: batches[r["family"],r["target"]].append(r)
    trains=defaultdict(list)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for _,by_family in collect_md(cfg,"train",pool):
            for f,traces in by_family.items():
                for i,v in enumerate(traces): trains[f,i].append(v)
    predicted=defaultdict(dict)
    fits={}
    for (fam,i),src in trains.items():
        pr=cfg["protocols"][fam]
        regs=batches[fam,i]
        observed=np.array([r["prefix_nm"] for r in regs])
        for h in pr["retained_history_frames"]:
            x,y=make_training(src,h,h)
            model=TokenDynamics.fit(x,y,ridge=pr["ridge"])
            seed=pr["seeds"][0]
            streams=[np.random.default_rng(frozen_seed(pr,seed,i,r["replica"],r["origin"],h)).normal(
                size=(10,32,1)).swapaxes(0,1) for r in regs]
            predicted[fam,i][f"historical_var{h}"]=[generate_batch(model,observed[:,-h:,None],np.stack(streams))[...,0]]
            fits[f"{fam}/{i}/legacy_var{h}"]=len(x)
        if fam!="T11":continue
        for name,arm in mem.arms_for(pr).items():
            h=arm["history_frames"]
            x,y=make_training(src,17,h)
            if arm["kind"]=="lag": model=TokenDynamics.fit(x,y,ridge=pr["ridge"])
            else: model=StreamingMemory.fit(x,y,half_life_ns=arm["half_life_ns"],stride_ns=1.,ridge=pr["ridge"])
            fits[f"{fam}/{i}/memory_{name}"]=len(x)
            curves=[]
            for seed in SEEDS:
                streams=[np.random.default_rng([seed,r["replica"],r["origin"],i]).normal(size=(10,32,1)).swapaxes(0,1)
                         for r in regs]
                eps=np.stack(streams)
                p=generate_batch(model,observed[:,-h:,None],eps) if arm["kind"]=="lag" else model.generate_batch(observed[...,None],eps)
                curves.append(p[...,0])
            predicted[fam,i]["historical_memory_"+name]=curves
    # Historical control forecasts are finished. Open independent full native references now.
    scores={identity(r):r for r in json_file(DEST/"scores.json")["rows"]}
    positions={identity(r):i for regs in batches.values() for i,r in enumerate(regs)}
    prefix_by_key={identity(r):r for r in prefix}
    delta=dict(prefix=0.,future=0.,historical_proper_score=0.)
    checks=0
    seen=set()
    jobs=[(r,f,p) for f,p in cfg["protocols"].items() for r in cfg["roles"][f+"_validation"]]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for fam,rec,series in pool.map(native_source,jobs):
            for i,trace in enumerate(series):
                task=task_for(cfg["protocols"][fam],i,rec["n_residues"],320)
                for o in ORIGINS:
                    k=fam,rec["system"],rec["replica"],i,o
                    case=benchmark_case(task,trace,o)
                    if case is None:
                        if k in scores: raise ValueError("native ineligible window has a score")
                        continue
                    row=scores[k]
                    seen.add(k)
                    delta["prefix"]=max(delta["prefix"],float(np.max(abs(case.prefix-prefix_by_key[k]["prefix_nm"]))))
                    delta["future"]=max(delta["future"],float(np.max(abs(trace[o+1:o+11]-row["truth"]))))
                    lead=case.label.event_frame-o if case.label.event else None
                    if lead!=row["event_lead"]: raise ValueError("independent native onset differs")
                    for a,results in predicted[fam,i].items():
                        index=positions[k]
                        new=[score_paths(task,v[index],case.label,survival=(fam=="T11")) for v in results]
                        old=row["scores"][a]
                        delta["historical_proper_score"]=max(delta["historical_proper_score"],float(np.max(abs(np.array(new)-old))))
                        checks+=len(old)
    if seen!=scores.keys() or max(delta.values())>1e-10:
        raise ValueError(f"native archived score, geometry or identity mismatch {len(seen)} {delta}")
    import json
    reserved=set(registered_groups(json.loads(admin._reference_file("data/splits/relational_confirmation.json"))))
    canon=json_file(Path("data/splits/global_canonical.json"))["systems"]
    private=[r for r in canon if r["cluster"] in reserved]
    intersections={}
    for role,records in cfg["roles"].items():
        shared={r["system"][:4].lower() for r in records}&{r["system"][:4].lower() for r in private}
        identical={r["seq_hash"] for r in records}&{r["seq_hash"] for r in private}
        if shared or identical: raise ValueError("sealed accession or sequence digest overlap")
        intersections[role]=dict(pdb_accessions=[],sequence_digests=[])
    _write(DEST/"audit.json",dict(independent_shapes="Rg via mass-weighted first and second moment shifted by the first atom; T01 direct C-alpha norm",
        admitted_only={"T01":108,"T11":564,"T11_events":58},historical_control_score_replays=checks,
        max_abs=delta,historical_fit_window_counts=fits,elapsed_s=perf_counter()-start,
        sealed_static_registry_overlap=intersections,summary_sha256=digest(DEST/"summary.json"),
        auditor_sha256=digest(Path(__file__)),failures=[]))


if __name__=="__main__": main()
