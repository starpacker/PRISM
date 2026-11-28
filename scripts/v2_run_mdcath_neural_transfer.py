"""Fit the source controls, seal permitted native mdCATH prefixes, and evaluate frozen neural routes."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter
import tomllib
import traceback

import h5py
import joblib
import numpy as np
import torch

from prism import data
from prism.v2.benchmark_scores import _mean_crps
from prism.v2.dynamics import TokenDynamics,generate_batch
from prism.v2.neural_memory import generate_physical
from prism.v2.streaming_memory import StreamingMemory
from scripts import v2_train_atlas_neural_memory as trainer
from scripts.v2_benchmark_atlas_rotamer_context import publish
from scripts.v2_benchmark_task_coverage import _write
from scripts.v2_replay_t03_taskspec import digest,json_file
from scripts.v2_transfer_neural_fastfolding import path_digest
from scripts.v2_transfer_neural_mdcath import ARMS,DEST,LONG,MODEL,OLD,ORIGINS,SEEDS,TRAIN,hold_three,innovations


def load_config():
    cfg=json_file(DEST/"config.json")
    if any(digest(Path(k))!=v for k,v in cfg["parent_sha256"].items()):
        raise ValueError("a source file differs from the frozen transfer protocol")
    return cfg


def identity(r):
    return r["family"],r["system"],r["replica"],r["target"],r["origin"]


def project_values(xyz,mass,ca,pairs,rg):
    # Native mdCATH values follow the original coordinate conversion, including source float32 rounding.
    xyz=np.asarray(xyz,dtype=float)
    if rg:
        centroid=np.einsum("tnd,n->td",xyz,mass)
        sizes=np.sqrt(np.einsum("tnd,n->t",(xyz-centroid[:,None])**2,mass))
    else:
        sizes=None
    out=[]
    for (an,ad),(bn,bd) in pairs:
        i,j=ca[(len(ca)-1)*an//ad],ca[(len(ca)-1)*bn//bd]
        out.append(np.linalg.norm(xyz[:,i]-xyz[:,j],axis=-1))
    return out,sizes


def read_md(args):
    r,families,stage,pairs=args
    path=Path(r["path"])
    stat=path.stat()
    if (r["temperature_k"]!=320 or stat.st_size!=r["source"]["size"] or stat.st_mtime_ns!=r["source"]["mtime_ns"]):
        raise ValueError("unregistered temperature or changed source")
    rep=data.inspect_mdcath(path,320,r["replica"])
    mass=data.atom_metadata(rep)[0] if "T11" in families else np.ones(rep.n_atoms)
    mass=mass/mass.sum()
    with h5py.File(path,"r") as f:
        group=data.md_group(f)
        names=data.mdcath_pdb_records(group)
        ca=np.flatnonzero([line[12:16].strip()=="CA" for line in names])
        if rep.system!=r["system"] or len(ca)!=r["n_residues"] or rep.n_frames<251 or rep.dt_ns!=1.:
            raise ValueError("source differs from original 251-frame 1 ns protocol")
        coords=group["320"][str(r["replica"])]["coords"]
        if coords.attrs["unit"]!="Angstrom":
            raise ValueError("mdCATH coordinate unit changed")
        if stage=="train":
            xyz=coords[:251]/10.
        else:
            pieces=[slice(o-16,o+1) if stage=="prefix" else slice(o+1,o+11) for o in ORIGINS]
            xyz=np.concatenate([coords[span]/10. for span in pieces])
    distances,rg=project_values(xyz,mass,ca,pairs if "T01" in families else [],"T11" in families)
    out={}
    if "T01" in families: out["T01"]=distances
    if "T11" in families: out["T11"]=[rg]
    return r,out


def collect_md(cfg,stage,pool):
    records={}
    for fam in ("T01","T11"):
        for r in cfg["roles"][fam+("_train" if stage=="train" else "_validation")]:
            k=(r["system"],r["replica"])
            if k not in records: records[k]=(r,[])
            records[k][1].append(fam)
    pairs=cfg["protocols"]["T01"]["observable"]["target_pair_fractions"]
    return pool.map(read_md,((r,f,stage,pairs) for r,f in records.values()))


def read_atlas(args):
    root,r,pairs=args
    if r["track"]!="train" or r["replica"]!=1 or digest(root/r["pdb"])!=r["pdb_sha256"]:
        raise ValueError("unregistered ATLAS source")
    rep=data.inspect_atlas(root/r["pdb"],1)
    stat=rep.path.stat()
    if rep.path!=root/r["xtc"] or dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns)!=r["xtc_stat"]:
        raise ValueError("ATLAS training source changed")
    step=int(round(1/rep.dt_ns))
    if abs(step*rep.dt_ns-1)>1e-9: raise ValueError("ATLAS clock incompatible")
    xyz=data.read_sample(rep,np.arange(0,rep.n_frames,step)).xyz_nm
    top=data.atlas_topology(rep.topology)
    mass=np.array([a.element.mass for a in top.atoms])
    ca=np.array([a.index for a in top.atoms if a.name=="CA"])
    distances,rg=project_values(xyz,mass/mass.sum(),ca,pairs,True)
    return r,{"T01":distances,"T11":[rg]}


def native_models(series):
    xs,ys=[],[]
    for v in series:
        starts=np.arange(len(v)-17)
        xs.append(v[starts[:,None]+np.arange(17)][...,None])
        ys.append(v[starts+17,None,None])
    x,y=np.concatenate(xs),np.concatenate(ys)
    models={}
    for w in (3,17):
        z=x[:,-w:]
        models[f"var{w}"]=TokenDynamics.fit(z,y,ridge=1e-4)
        models[f"ema{w}"]=StreamingMemory.fit(z,y,half_life_ns=2.,stride_ns=1.,ridge=1e-4)
    return models,len(y)


def prepare(cfg,workers):
    start=perf_counter()
    groups=defaultdict(list)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        atlas_root=Path(tomllib.loads(Path("configs/local.toml").read_text())["paths"]["atlas"])
        pairs=cfg["protocols"]["T01"]["observable"]["target_pair_fractions"]
        for dataset,records in (("mdcath",collect_md(cfg,"train",pool)),("atlas",pool.map(read_atlas,(
                (atlas_root,r,pairs) for r in cfg["r1_atlas"])))):
            for _,table in records:
                for fam,values in table.items():
                    for i,v in enumerate(values): groups[fam,i,dataset].append(v)
        fits,stats={},{}
        for (fam,i,dataset),series in groups.items():
            fitted,n=native_models(series)
            fits[fam,i,dataset]=fitted
            stats[f"{fam}/{i}/{dataset}"]=dict(sources=len(series),shared_fit_windows=n)
        publish(DEST/"controls.joblib",lambda p:joblib.dump(fits,p,compress=3))
        fit_s=perf_counter()-start
        rows,counts=[],defaultdict(int)
        for r,table in collect_md(cfg,"prefix",pool):
            for fam,series in table.items():
                for i,seq in enumerate(series):
                    theta=cfg["protocols"]["T11"]["event"]["training_scale_nm"]*r["n_residues"]**(1/3) if fam=="T11" else None
                    for o,h in zip(ORIGINS,seq.reshape(-1,17),strict=True):
                        counts[fam+"/candidates"]+=1
                        if theta is not None and h[-1]>theta: continue
                        counts[fam+"/eligible"]+=1
                        rows.append(dict(family=fam,system=r["system"],replica=r["replica"],cluster=r["cluster"],
                            n_ca=r["n_residues"],temperature_k=320,threshold_nm=theta,target=i,origin=o,prefix_nm=h.tolist()))
    rows.sort(key=identity)
    if counts["T01/eligible"]!=108 or counts["T11/eligible"]!=564 or len({identity(r) for r in rows})!=len(rows):
        raise ValueError(f"prefix-only risk or denominator differs from registration {counts}")
    _write(DEST/"prefixes.json",dict(rows=rows,config_sha256=digest(DEST/"config.json")))
    _write(DEST/"preparation.json",dict(training=stats,counts=dict(counts),fit_and_source_projection_s=fit_s,
        native_prefix_s=perf_counter()-start-fit_s,workers=workers,hashes={p:digest(DEST/p) for p in ("prefixes.json","controls.joblib")}))


def new_forecasts(cfg,rows,*,tensor=False):
    stored=json_file(DEST/"preparation.json")
    if any(digest(DEST/p)!=v for p,v in stored["hashes"].items()):
        raise ValueError("changed control or prefix payload")
    fits=joblib.load(DEST/"controls.joblib")
    modelsets={s:trainer.load_ensemble(MODEL,seed=s) for s in TRAIN}
    result=defaultdict(dict)
    sig,elapsed,negative={},defaultdict(float),defaultdict(int)
    for fam,i in (("T01",0),("T01",1),("T11",0)):
        batch=[r for r in rows if r["family"]==fam and r["target"]==i]
        keys=[identity(r) for r in batch]
        full=np.array([r["prefix_nm"] for r in batch])
        fine=hold_three(full[:,-3:])
        scale=np.array([cfg["atlas_rg_scale_per_nca_cuberoot"]*r["n_ca"]**(1/3) if fam=="T11" else 1. for r in batch])
        encoding="T11" if fam=="T11" else "T04"
        for seed in SEEDS:
            z,noise=innovations(keys,seed)
            for source in ("mdcath","atlas"):
                for arm,m in fits[fam,i,source].items():
                    before=perf_counter()
                    w=3 if arm.endswith("3") else 17
                    p=(generate_batch(m,full[:,-w:,None],z) if isinstance(m,TokenDynamics) else m.generate_batch(full[:,-w:,None],z))[...,0]
                    name=source+"_"+arm
                    elapsed[name]+=perf_counter()-before
                    negative[name]+=int(np.sum(p<0))
                    result[fam,i][name,seed]=p
            for s,(models,norms) in modelsets.items():
                for (a,fit_seed),m in models.items():
                    if a=="frozen_linear" and s!=TRAIN[0]: continue
                    name=a if a=="frozen_linear" else f"{a}_{s}"
                    t=perf_counter()
                    if tensor:
                        norm=norms[encoding]
                        h=(np.log(fine/scale[:,None])-norm["location"][0])/norm["scale"][0]
                        types=torch.full((len(h),),2 if fam=="T11" else 1,dtype=torch.long)
                        with torch.inference_mode():
                            v=m.rollout(torch.from_numpy(h),types,torch.from_numpy(noise[...,0])).numpy()
                        paths=np.exp(v*norm["scale"][0]+norm["location"][0])*scale[:,None,None]
                    else:
                        paths=generate_physical(m,encoding,fine,noise,norms,scale=scale)
                    elapsed[name]+=perf_counter()-t
                    sig[f"{fam}/{i}/{name}/{seed}"]=path_digest(paths)
                    result[fam,i][name,seed]=paths[...,9::10].copy()
        result[fam,i]["persistence",0]=np.broadcast_to(full[:,-1,None,None],(len(full),1,10))
    return result,sig,dict(elapsed),dict(negative)


def forecast(cfg):
    rows=json_file(DEST/"prefixes.json")["rows"]
    _,signatures,timings,negative=new_forecasts(cfg,rows)
    _write(DEST/"forecasts.json",dict(config_sha256=digest(DEST/"config.json"),signatures=signatures,
        training_checkpoints={str(s):digest(MODEL/f"seed_{s}.json") for s in TRAIN},
        recorded_at="all 100 internal neural steps, before reading development future",seconds_by_arm=timings,
        negative_raw_nm_draws_by_control=negative,prefix_sha256=digest(DEST/"prefixes.json")))


def score_set(family,p,truth,threshold):
    if family=="T01":
        return _mean_crps(p,truth)
    yes=p>threshold
    pred=np.logical_or.accumulate(yes[:,:-1]&yes[:,1:],axis=1).mean(axis=0)
    ref=truth>threshold
    true=np.logical_or.accumulate(ref[:-1]&ref[1:])
    return float(np.mean((pred-true)**2))


def old_results():
    historic=defaultdict(dict)
    for table in json_file(OLD)["protocols"]:
        if table["id"] not in {"mdcath-t01-p4","mdcath-t11-p3"}: continue
        fam="T01" if table["id"]=="mdcath-t01-p4" else "T11"
        for r in table["prediction_rows"]:
            if r["track"]!="validation": raise ValueError("historical results contain an unadmitted track")
            k=fam,r["system"],r["replica"],r["target"],r["origin"]
            n="historical_persistence" if r["arm"]=="persistence" else f"historical_var{r['history']}"
            historic[k][n]=[r["score"]]
    for r in json_file(LONG)["results"][0]["rows"]:
        if r["track"]!="validation": raise ValueError("historical EMA outside admitted track")
        k="T11",r["system"],r["replica"],r["task"],r["origin"]
        historic[k].setdefault("historical_memory_"+r["arm"],[]).append(r["score"])
    return historic


def summarize(rows):
    summaries={}
    for fam in ("T01","T11"):
        subset=[r for r in rows if r["family"]==fam]
        groups=sorted({r["cluster"] for r in subset})
        sets={"all":subset}
        if fam=="T01":
            sets.update({f"target_{i}":[r for r in subset if r["target"]==i] for i in (0,1)})
        for part,records in sets.items():
            arms=list(records[0]["scores"])
            per_group={g:{a:float(np.mean([np.mean(r["scores"][a]) for r in records if r["cluster"]==g]))
                          for a in arms} for g in groups}
            macros={a:float(np.mean([v[a] for v in per_group.values()])) for a in arms}
            idx=np.random.default_rng(20261202).integers(len(groups),size=(5000,len(groups)))
            contrasts={}
            for a in arms:
                if a=="four_multi":continue
                v=np.array([row["four_multi"]-row[a] for row in per_group.values()])
                contrasts[a]=dict(delta=float(v.mean()),ci95=np.quantile(v[idx].mean(axis=1),[.025,.975]).tolist(),
                                  clusters_lower=int(np.sum(v<0)))
            summaries[f"{fam}/{part}"]=dict(clusters=len(groups),instances=len(records),temperature_k=320,
                positive_instances=sum(r["event_lead"] is not None for r in records) if fam=="T11" else None,
                per_cluster=per_group,macro=macros,primary_minus=contrasts)
    return summaries


def evaluate(cfg,workers):
    start=perf_counter()
    pre=json_file(DEST/"forecasts.json")
    rows=json_file(DEST/"prefixes.json")["rows"]
    original,signatures,_,_=new_forecasts(cfg,rows)
    if signatures!=pre["signatures"]: raise ValueError("sealed source-only path hashes changed")
    direct,_,_,_=new_forecasts(cfg,rows,tensor=True)
    delta=0.
    n_paths=0
    for fi,methods in direct.items():
        for (a,s),v in methods.items():
            if a=="frozen_linear" or any(a.startswith(k+"_") for k in ARMS):
                delta=max(delta,float(np.max(abs(v-original[fi][a,s]))))
                n_paths+=v.size//10
    if delta>1e-10: raise ValueError("independent PyTorch physical rollout disagrees")
    del direct
    stop=perf_counter()
    # Reference futures are opened only after every frozen source-only model has independently replayed.
    historic=old_results()
    targets={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for rec,values in collect_md(cfg,"future",pool):
            for f,x in values.items():
                for i,v in enumerate(x):
                    for o,y in zip(ORIGINS,v.reshape(-1,10),strict=True):
                        targets[f,rec["system"],rec["replica"],i,o]=y
    scored=[]
    max_persistence=0.
    cnt=defaultdict(int)
    for r in rows:
        k=identity(r)
        y=targets[k]
        f,i=r["family"],r["target"]
        j=cnt[f,i]
        cnt[f,i]+=1
        scores=defaultdict(list)
        for (arm,seed),path in original[f,i].items():
            scores[arm].append(score_set(f,path[j],y,r["threshold_nm"]))
        for arm in ARMS:
            scores[arm]=[v for s in TRAIN for v in scores[f"{arm}_{s}"]]
        max_persistence=max(max_persistence,abs(scores["persistence"][0]-historic[k]["historical_persistence"][0]))
        hits=np.flatnonzero((y[1:]>r["threshold_nm"])&(y[:-1]>r["threshold_nm"])) if f=="T11" else []
        item={k:v for k,v in r.items() if k!="prefix_nm"}
        scored.append(dict(item,event_lead=(int(hits[0])+1 if len(hits) else None),truth=y.tolist(),scores=dict(scores)|historic[k]))
    if (len(scored)!=len(historic) or max_persistence>1e-12 or sum(r["event_lead"] is not None for r in scored)!=58):
        raise ValueError("native future scoring disagrees with the original denominator or labels")
    _write(DEST/"scores.json",dict(rows=scored,forecast_sha256=digest(DEST/"forecasts.json")))
    _write(DEST/"summary.json",dict(schema=cfg["schema"],groups=summarize(scored),matched_native_risk_sets=dict(
        T01=108,T11=564,T11_events=58),physical_audit=dict(three_frames="obs[-2],obs[-1],obs[0]",fine_steps=100,
        independent_backend="PyTorch tensor rollout on train-standardized physical coordinates",audited_paths=n_paths,
        max_abs_native_lead_generated_nm=delta,max_abs_recomputed_historical_persistence=max_persistence),
        source_sha256={f:digest(DEST/f) for f in ("config.json","preparation.json","controls.joblib","prefixes.json","forecasts.json","scores.json")},
        evaluation_code_sha256=digest(Path(__file__)),seconds=dict(double_replay_before_reference=stop-start,
            native_reference_and_scores=perf_counter()-stop),failures=[]))


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","forecast","evaluate"))
    parser.add_argument("--workers",type=int,choices=range(1,5),default=4)
    args=parser.parse_args()
    torch.set_num_threads(1)
    try:
        cfg=load_config()
        if args.stage=="prepare": prepare(cfg,args.workers)
        elif args.stage=="forecast":forecast(cfg)
        else: evaluate(cfg,args.workers)
    except Exception:
        _write(DEST/f"{args.stage}_failure.json",dict(traceback=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
