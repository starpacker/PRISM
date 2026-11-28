"""Measure joint chi1 dynamics and first-passage calibration with frozen native development outcomes."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import time
import tomllib
import traceback

import numpy as np
import torch

from prism.v2 import atlas
from prism.v2.benchmark_scores import circular_passage_cdf
from prism.v2.operators import execute
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_shared_kernel as kernel
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_evaluate_atlas_neural_memory as neural
from scripts import v2_register_atlas_neural_evaluation as reg
from scripts import v2_train_atlas_chi1_coupled as fit

digest=reg.digest
METRICS={"T02":("energy",),"T03":("onset_brier","terminal_brier","energy")}


def rollout(anchor,weights,prefix,noise):
    """Free 50-step inference. Inputs contain physical prefixes and independently supplied innovations."""
    prefix,noise=np.asarray(prefix),np.asarray(noise)
    if prefix.ndim!=2 or prefix.shape[1]!=21 or noise.ndim!=4 or noise.shape[0]!=len(prefix) or noise.shape[2:]!=(50,2):
        raise ValueError("expected 21 angular observations and 50 two-channel innovations")
    if not np.isfinite(prefix).all() or not np.isfinite(noise).all():
        raise ValueError("nonfinite observed physical rollout inputs")
    xy=controls.encode("T02",prefix)
    mean,scale,coef,chol=(np.asarray(anchor[k]) for k in ("mean","scale","coef","noise"))
    history=(xy-mean)/scale
    past=history[:,0]
    decay=anchor["decay"]
    for j in range(20):
        past=decay*past+(1-decay)*history[:,j]
    past,current=past[:,None],history[:,-1,None]
    sigma=np.linalg.norm(chol,axis=1)
    out=np.empty(noise.shape[:-1])
    for i in range(50):
        c=np.tanh(current)
        correction=np.tanh(weights[:,0]+c[...,None]*weights[:,1]+np.tanh(past-current)[...,None]*weights[:,2]+(c*c)[...,None]*weights[:,3])
        drift=past@coef[:2]+current@coef[2:4]+coef[4]
        nxt=drift+sigma*.50*correction[...,0]+np.exp(.65*correction[...,1])*(noise[:,:,i]@chol.T)
        xy=nxt*scale+mean
        if np.any(np.all(xy==0,axis=-1)):
            raise ValueError("undefined predicted angular direction")
        out[:,:,i]=np.arctan2(xy[...,0],xy[...,1])
        past,current=decay*past+(1-decay)*current,nxt
    if not np.isfinite(out).all():
        raise ValueError("nonfinite free angular path")
    return out


def scores(family,paths,prefixes,tasks,future,truth_leads):
    # The circular energy is the original full 50-lead observable score; use
    # its exact sample-pair implementation with a path label independent of the event.
    from prism.v2.labels import FutureLabel
    labels=[FutureLabel(start=20,horizon_frames=50,values=y) for y in future]
    energy=neural.trial.score_ensembles(tasks[0],"T02",paths[:,None],labels)[:,0]
    if family=="T02":
        return {"energy":energy},None
    cdf=np.stack([circular_passage_cdf(task,p,h) for task,p,h in zip(tasks,prefixes,paths,strict=True)])
    truth=np.arange(1,50)[None,:]>=np.array([50 if t is None else t for t in truth_leads])[:,None]
    residual=(cdf-truth)**2
    return dict(energy=energy,onset_brier=residual.mean(axis=1),terminal_brier=residual[:,-1]),cdf


def setup(dest,seed):
    cfg=reg.read(dest/"config.json")
    state=reg.read(dest/f"fit_{seed}.json")
    meta=reg.read(dest/"training.json")
    if (state["seed"]!=seed or state["config_sha256"]!=digest(dest/"config.json") or state["training_sha256"]!=digest(dest/"training.json")
            or any(digest(Path(p))!=v for p,v in cfg["sources"].items())):
        raise ValueError("fit or preregistered sources changed")
    models={arm:(meta["anchors"][arm.split("_")[0]],np.array(state["models"][arm]["weights"])) for arm in fit.ARMS}
    if seed==fit.SEEDS[0]:
        models.update({f"{factor}_anchor":(anchor,np.zeros((2,4,2))) for factor,anchor in meta["anchors"].items()})
    return models


def inputs():
    cfg,records,programs,targets=neural.read_inputs(reg.DEST)
    rows=[r for r in records if r["family"] in METRICS]
    t03_ref={tuple(r["key"]):r for r in reg.rot.packed_read(reg.CONTEXT/"forecast.json.gz")["rows"]}
    neuro={tuple(r["identity"]):r for r in reg.rot.packed_read(reg.DEST/"combined.json.gz")["rows"]}
    if len(rows)!=3923 or len(t03_ref)!=2961 or not set(neural.identities(rows))<=neuro.keys():
        raise ValueError("different preregistered development cohort")
    return cfg,rows,programs,targets,t03_ref,neuro


def chosen_probes(rows):
    chosen={}
    for row in sorted(rows,key=controls._window_key):
        chosen.setdefault((row["track"],row["family"]),controls._window_key(row))
    if len(chosen)!=6:
        raise ValueError("missing development track or task")
    return {k:i for i,(_,k) in enumerate(sorted(chosen.items()))}


def shard(dest,seed):
    started=time.perf_counter()
    models=setup(dest,seed)
    cfg,rows,programs,targets,parent,_=inputs()
    chosen=chosen_probes(rows)
    logs,probes,timings=[],{},defaultdict(float)
    matched=0
    for group in neural.batches(rows,programs):
        family=group[0]["family"]
        keys=neural.identities(group)
        x=np.array([r["prefix"] for r in group])
        tasks=[programs[r["task_sha256"]] for r in group]
        target=[targets[k]["future"] for k in keys]
        leads=[targets[k]["event_lead"] for k in keys]
        outputs=[dict(identity=list(k),family=family,seeded={},paths_sha256={}) for k in keys]
        for i,sample_seed in enumerate(cfg["sample_seeds"][family]):
            noise=neural.noise_for(family,group,sample_seed,32)
            for arm,(anchor,w) in models.items():
                tick=time.perf_counter()
                paths=rollout(anchor,w,x,noise)
                timings[arm]+=time.perf_counter()-tick
                tick=time.perf_counter()
                values,cdf=scores(family,paths,x,tasks,target,leads)
                for j,k in enumerate(keys):
                    metrics=outputs[j]["seeded"].setdefault(arm,{})
                    for metric,v in values.items():
                        metrics.setdefault(metric,[]).append(float(v[j]))
                    outputs[j]["paths_sha256"].setdefault(arm,[]).append(neural.path_digest(paths[j]))
                    if k in chosen:
                        probes[f"p{chosen[k]}_{arm}_{i}"]=paths[j].copy()
                    if arm=="joint_anchor" and family=="T03":
                        r=group[j]
                        original=parent[r["system"],r["replica"],r["origin"],r["query"]]["cdf"]["target_ema"][i]
                        if not np.array_equal(cdf[j],original):
                            raise ValueError("joint anchor failed to reproduce the historical pure target EMA CDF")
                        matched+=len(original)
                timings["readout_hash"]+=time.perf_counter()-tick
        logs.extend(outputs)
    if seed==fit.SEEDS[0] and matched!=2961*3*49:
        raise ValueError("incomplete historical anchor check")
    base=f"seed_{seed}"
    reg.rot.packed_write(dest/f"{base}.raw.json.gz",dict(rows=logs))
    with (dest/f"{base}.npz").open("xb") as f:
        np.savez_compressed(f,**probes)
    coverage._write(dest/f"{base}.json",dict(seed=seed,train_sha256=digest(dest/f"fit_{seed}.json"),
        source_sha256=digest(Path(__file__)), raw_sha256=digest(dest/f"{base}.raw.json.gz"),
        probe_sha256=digest(dest/f"{base}.npz"),reference_cdf_values=matched,windows=len(logs),
        timings_s=timings,elapsed_s=time.perf_counter()-started,failures=[]))


def replay(dest,cfg,rows,programs,targets,byseed):
    indexed={controls._window_key(r):r for r in rows}
    cases={controls._case_key(c):c for c in reg.read(reg.ROT/"config.json")["cases"] if c["track"]!="train"}
    root=Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
    checks=[]
    for seed in fit.SEEDS:
        models=setup(dest,seed)
        with np.load(dest/f"seed_{seed}.npz",allow_pickle=False) as probes:
            for k,id_ in chosen_probes(rows).items():
                r=indexed[k]
                family=r["family"]
                task=programs[r["task_sha256"]]
                rep,stride=kernel.geometry(root,cases[controls._case_key(r)])
                o=r["origin"]
                x=execute(task.observable,atlas.build_structure(rep,(np.arange(-20,1)+o)*stride))
                if not np.array_equal(x,r["prefix"]):
                    raise ValueError("native prefix changed")
                bundles=[]
                for i,s in enumerate(cfg["sample_seeds"][family]):
                    noise=neural.noise_for(family,[r],s,32)
                    for arm,(anchor,w) in models.items():
                        p=rollout(anchor,w,x[None],noise)
                        bundles.append((arm,i,p))
                y=execute(task.observable,atlas.build_structure(rep,(np.arange(1,51)+o)*stride))
                if not np.array_equal(y,targets[k]["future"]):
                    raise ValueError("reference future changed")
                exact=0
                max_path=max_score=0.
                for arm,i,p in bundles:
                    v=probes[f"p{id_}_{arm}_{i}"]
                    if neural.path_digest(v)!=byseed[seed][k]["paths_sha256"][arm][i]:
                        raise ValueError("saved probe mismatch")
                    exact+=int(neural.path_digest(p[0])==neural.path_digest(v))
                    max_path=max(max_path,float(np.max(np.abs(np.angle(np.exp(1j*(p[0]-v)))))))
                    actual,_=scores(family,p,x[None],[task],[y],[targets[k]["event_lead"]])
                    reported=byseed[seed][k]["seeded"][arm]
                    max_score=max(max_score,*[abs(float(value[0])-reported[name][i]) for name,value in actual.items()])
                if max_path>1e-10 or max_score>1e-12:
                    raise ValueError("independent native scoring or paths differ")
                checks.append(dict(key=list(k),family=family,training_seed=seed,ensembles=len(bundles),exact=exact,max_path=max_path,max_score=max_score))
    return checks


def summarize(dest):
    began=time.perf_counter()
    cfg,rows,programs,targets,_,neuro=inputs()
    seeds={}
    for seed in fit.SEEDS:
        base=f"seed_{seed}"
        log=reg.read(dest/f"{base}.json")
        raw=dest/f"{base}.raw.json.gz"
        if (log["raw_sha256"]!=digest(raw) or log["probe_sha256"]!=digest(dest/f"{base}.npz")
                or log["train_sha256"]!=digest(dest/f"fit_{seed}.json") or log["failures"]):
            raise ValueError("seed parents changed")
        vals=reg.rot.packed_read(raw)["rows"]
        seeds[seed]={tuple(v["identity"]):v for v in vals}
        if len(vals)!=len(rows) or seeds[seed].keys()!=set(neural.identities(rows)):
            raise ValueError("seed denominator changed")
    checks=replay(dest,cfg,rows,programs,targets,seeds)
    coverage._write(dest/"replay.json",dict(checks=checks,failures=[]))
    references={controls._window_key(r):r for r in reg.rot.packed_read(reg.ROT/"raw.json.gz")["rows"]}
    cells=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for r in rows:
        k=controls._window_key(r)
        f=r["family"]
        for met in METRICS[f]:
            values={}
            for arm in fit.ARMS:
                v=[]
                for seed in fit.SEEDS:
                    val=float(np.mean(seeds[seed][k]["seeded"][arm][met]))
                    v.append(val)
                    values[f"{arm}_{seed}"]=val
                values[arm]=float(np.mean(v))
            for name in ("joint_anchor","diagonal_anchor"):
                values[name]=float(np.mean(seeds[fit.SEEDS[0]][k]["seeded"][name][met]))
            if met==("energy" if f=="T02" else "onset_brier"):
                values.update(neuro[k]["scores"])
            if f=="T03" and met=="terminal_brier":
                values.update({a:s[met] for a,s in references[k]["scores"].items()})
            for a,val in values.items():
                cells[r["track"],f,met][a][r["cluster"]].append(val)
    stats={}
    for (role,f,met),m in cells.items():
        groups=sorted(m["joint_passage"])
        vectors={a:np.array([np.mean(v[c]) for c in groups]) for a,v in m.items()}
        n=len(groups)
        draws=np.random.default_rng(controls.BOOTSTRAP_SEED).integers(n,size=(5000,n))
        contrasts={}
        def stat(delta):
            return dict(mean=float(delta.mean()),ci95=np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist())
        for a,b in [(a,b) for a in ("joint_passage","joint_energy","diagonal_passage","diagonal_energy","joint_anchor") for b in m
                    if a!=b and not b.endswith(tuple(map(str,fit.SEEDS)))]:
            contrasts[a+"-"+b]=stat(vectors[a]-vectors[b])
        interaction=(vectors["joint_passage"]-vectors["joint_energy"])-(vectors["diagonal_passage"]-vectors["diagonal_energy"])
        primary=stats.setdefault(role,{}).setdefault(f,{})
        primary[met]=dict(clusters=n,windows=sum(map(len,m["joint_passage"].values())),cluster_ids=groups,
            macro={a:float(v.mean()) for a,v in vectors.items()},per_cluster={a:v.tolist() for a,v in vectors.items() if a in (*fit.ARMS,"joint_anchor","diagonal_anchor")},
            paired=contrasts,coupling_by_passage_interaction=stat(interaction))
    coverage._write(dest/"summary.json",dict(roles=stats,parents={str(dest/f"seed_{s}.json"):digest(dest/f"seed_{s}.json") for s in fit.SEEDS},
        replay_sha256=digest(dest/"replay.json"),elapsed_s=time.perf_counter()-began,failures=[]))


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("shard","summary"))
    parser.add_argument("--out",type=Path,default=fit.DEST)
    parser.add_argument("--seed",type=int,choices=fit.SEEDS)
    args=parser.parse_args()
    torch.set_num_threads(1)
    try:
        if args.stage=="shard" and args.seed is not None:
            shard(args.out,args.seed)
        elif args.stage=="summary":
            summarize(args.out)
        else:
            raise ValueError("supply an independent training seed")
    except Exception:
        coverage._write(args.out/f"{args.stage}_{args.seed}.{time.time_ns()}.failure.json",dict(error=traceback.format_exc()))
        raise
    print(args.stage,args.seed,flush=True)


if __name__=="__main__":
    main()
