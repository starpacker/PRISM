"""Score frozen shared neural dynamics against four independent physical readouts on legal development prefixes."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import tomllib
import traceback

import numpy as np

from prism.v2 import atlas,dynamics
from prism.v2.benchmark_scores import circular_passage_cdf,score_passage_cdf
from prism.v2.labels import label_future
from prism.v2.neural_memory import generate_physical
from prism.v2.operators import execute
from prism.v2.taskspec import parse_task
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_shared_kernel as kernel
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_evaluate_atlas_cluster_scaling as scaling
from scripts import v2_register_atlas_neural_evaluation as reg
from scripts import v2_train_atlas_neural_memory as training

DEST=reg.DEST
FIT=reg.BASE/"atlas_neural_memory_v1"
ARMS=training.ARMS
SEEDS=training.TRAIN_SEEDS
BATCH=32
digest=reg.digest


def identities(rows):
    return [controls._window_key(r) for r in rows]


def noise_for(family,rows,seed,draws):
    if family=="T03":
        if draws!=32:
            raise ValueError("incorrect rotamer draw count")
        arrays=[]
        for r in rows:
            key=[r["system"],r["replica"],r["origin"],r["query"]]
            index=int.from_bytes(sha256(json.dumps(key).encode()).digest()[:4],"little")
            rng=np.random.default_rng(np.random.SeedSequence([seed,index]))
            arrays.append(rng.normal(size=(32,50,2)))
        return np.stack(arrays)
    dimension=2 if family=="T02" else 1
    keys=trial.forecast_seed_keys(identities(rows))
    return trial.forecast_innovations(keys,seed,50,dimension+1,draws//trial.SAMPLES)[...,:dimension]


def primary_scores(family,tasks,prefixes,paths,labels):
    if family=="T03":
        scores=[]
        for task,prefix,ensemble,label in zip(tasks,prefixes,paths,labels,strict=True):
            cdf=circular_passage_cdf(task,prefix,ensemble)
            scores.append(score_passage_cdf(task,cdf,label))
        return np.asarray(scores)
    return trial.score_ensembles(tasks[0],family,paths[:,None],labels)[:,0]


def probe_keys(rows):
    chosen={}
    for row in sorted(rows,key=controls._window_key):
        chosen.setdefault((row["track"],row["family"]),controls._window_key(row))
    if len(chosen)!=12:
        raise ValueError("need all four families in three development roles")
    return {k:i for i,(_,k) in enumerate(sorted(chosen.items()))}


def batches(rows,programs):
    grouped=defaultdict(list)
    for r in rows:
        task=programs[r["task_sha256"]]
        p=task.prediction
        grouped[r["family"],p.direction,p.threshold,p.dwell_ns,p.horizon_ns].append(r)
    for group in grouped.values():
        for i in range(0,len(group),BATCH):
            yield group[i:i+BATCH]


def path_digest(p):
    return sha256(np.ascontiguousarray(p).tobytes()).hexdigest()


def read_inputs(dest):
    bound=reg.read(dest/"registry.json")["hashes"]
    if any(digest(dest/k)!=v for k,v in bound.items()):
        raise ValueError("frozen observed inputs or scorer changed")
    cfg=reg.read(dest/"config.json")
    inputs=reg.rot.packed_read(dest/"prefixes.json.gz")
    targets=reg.rot.packed_read(dest/"targets.json.gz")
    rows=inputs["rows"]
    if identities(rows)!=identities(targets["rows"]) or len(set(identities(rows)))!=len(rows):
        raise ValueError("unpaired unique native evaluation rows")
    tasks={h:parse_task(raw) for h,raw in inputs["programs"].items()}
    if any(t.hash!=h for h,t in tasks.items()):
        raise ValueError("perturbed task program")
    return cfg,rows,tasks,dict(zip(identities(rows),targets["rows"],strict=True))


def parents(dest,fit,seed):
    paths=[dest/"registry.json",fit/"config.json",fit/"training.json",fit/f"seed_{seed}.json",
           *[fit/f"{arm}_{seed}.pt" for arm in ARMS]]
    return {str(p):digest(p) for p in paths}


def shard(dest,fit,seed):
    started=time.perf_counter()
    path=dest/f"neural_{seed}.raw.json.gz"
    probe=dest/f"neural_{seed}.probes.npz"
    log=dest/f"neural_{seed}.json"
    if any(p.exists() for p in (path,probe,log)):
        raise FileExistsError(log)
    cfg,rows,programs,targets=read_inputs(dest)
    sources=parents(dest,fit,seed)
    models,norms=training.load_ensemble(fit,seed=seed)
    if not np.array_equal(norms["T03"]["location"],norms["T02"]["location"]) or not np.array_equal(norms["T03"]["scale"],norms["T02"]["scale"]):
        raise ValueError("T03 zero-shot transfer requires identical physical normalization to T02")
    if seed!=SEEDS[0]:
        del models["frozen_linear",0]
    selected=probe_keys(rows)
    raw,saved,timings=[],{},defaultdict(float)
    anchor={controls._window_key(r):r for r in reg.rot.packed_read(reg.NOISE/"raw.json.gz")}
    anchor_error=0.
    for group in batches(rows,programs):
        family=group[0]["family"]
        tasks=[programs[r["task_sha256"]] for r in group]
        keys=identities(group)
        prefix=np.array([r["prefix"] for r in group])
        scale=np.array([r["physical_scale"] for r in group])
        labels=[label_future(task,np.r_[x,targets[k]["future"]],20) for x,k,task in zip(prefix,keys,tasks,strict=True)]
        if any((l.event_frame-l.start if l.event else None)!=targets[k]["event_lead"] for k,l in zip(keys,labels,strict=True)):
            raise ValueError("native scoring label changed")
        block=[dict(identity=list(k),family=family,seeded={},path_sha256={}) for k in keys]
        for si,sample_seed in enumerate(cfg["sample_seeds"][family]):
            tick=time.perf_counter()
            noise=noise_for(family,group,sample_seed,cfg["draws"][family])
            timings["innovations"]+=time.perf_counter()-tick
            for (arm,_),model in models.items():
                tick=time.perf_counter()
                paths=generate_physical(model,family,prefix,noise,norms,scale)
                timings[arm]+=time.perf_counter()-tick
                if paths.shape!=(len(group),cfg["draws"][family],50):
                    raise ValueError("changed physical rollout shape")
                tick=time.perf_counter()
                scores=primary_scores(family,tasks,prefix,paths,labels)
                for i,k in enumerate(keys):
                    block[i]["seeded"].setdefault(arm,[]).append(float(scores[i]))
                    block[i]["path_sha256"].setdefault(arm,[]).append(path_digest(paths[i]))
                    if k in selected:
                        saved[f"p{selected[k]}_{arm}_{si}"]=paths[i].copy()
                    if arm=="frozen_linear" and family!="T03":
                        baseline=anchor[k]["seeded"]["shared_drift_calibrated_noise"][si]
                        anchor_error=max(anchor_error,abs(float(scores[i])-baseline))
                timings["readout_and_hashes"]+=time.perf_counter()-tick
        raw.extend(block)
    if anchor_error>1e-10 or len(raw)!=len(rows) or len(saved)!=12*3*len(models):
        raise ValueError(f"incomplete shard or mismatch to earlier three-family physical anchor: {anchor_error=}")
    reg.rot.packed_write(path,dict(training_seed=seed,rows=raw))
    with probe.open("xb") as f:
        np.savez_compressed(f,**saved)
    coverage._write(log,dict(parents=sources,seed=seed,raw_sha256=digest(path),probes_sha256=digest(probe),
        elapsed_s=time.perf_counter()-started,timings_s=dict(timings),code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        source_sha256={str(p):digest(Path(p)) for p in ("scripts/v2_evaluate_atlas_neural_memory.py","prism/v2/neural_memory.py","prism/v2/benchmark_scores.py",
            "prism/v2/labels.py","prism/v2/operators.py","scripts/v2_benchmark_atlas_context.py")},rows=len(raw),arms=len(models),
        max_seeded_frozen_linear_reference_error=anchor_error,failures=[]))


def native_replay(dest,fit,rows,programs,shards,targets,cfg):
    selected=probe_keys(rows)
    bykey={controls._window_key(r):r for r in rows}
    cases={controls._case_key(c):c for c in reg.read(reg.ROT/"config.json")["cases"] if c["track"]!="train"}
    root=Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
    fresh={}
    for k in selected:
        r=bykey[k]
        case=cases[controls._case_key(r)]
        rep,stride=kernel.geometry(root,case)
        obs=atlas.build_structure(rep,(np.arange(-20,1)+r["origin"])*stride)
        task=programs[r["task_sha256"]]
        x=execute(task.observable,obs)
        if not np.array_equal(x,r["prefix"]):
            raise ValueError("separately opened native prefix changed")
        fresh[k]=(rep,stride,x)
    checks=[]
    for seed in SEEDS:
        models,norms=training.load_ensemble(fit,seed=seed)
        if seed!=SEEDS[0]:
            del models["frozen_linear",0]
        with np.load(dest/f"neural_{seed}.probes.npz",allow_pickle=False) as probes:
            for k,index in selected.items():
                r=bykey[k]
                family=r["family"]
                task=programs[r["task_sha256"]]
                rep,stride,prefix=fresh[k]
                bundles=[]
                for si,ss in enumerate(cfg["sample_seeds"][family]):
                    noise=noise_for(family,[r],ss,cfg["draws"][family])
                    for (arm,_),m in models.items():
                        p=generate_physical(m,family,prefix[None],noise,norms,r["physical_scale"])
                        bundles.append((arm,si,p))
                frame=r["origin"]
                truth=execute(task.observable,atlas.build_structure(rep,(np.arange(1,51)+frame)*stride))
                if not np.array_equal(truth,targets[k]["future"]):
                    raise ValueError("separate native future differs from evaluator")
                label=label_future(task,np.r_[prefix,truth],20)
                max_path=max_score=0.
                exact=0
                for a,i,p in bundles:
                    saved=probes[f"p{index}_{a}_{i}"]
                    if shards[seed][k]["path_sha256"][a][i]!=path_digest(saved):
                        raise ValueError("stored ensemble differs from shard hash")
                    exact+=int(path_digest(p[0])==path_digest(saved))
                    diff=p[0]-saved
                    if family in ("T03","T02"):
                        diff=np.angle(np.exp(1j*diff))
                    max_path=max(max_path,float(np.abs(diff).max()))
                    score=primary_scores(family,[task],prefix[None],p,[label])[0]
                    max_score=max(max_score,abs(float(score)-shards[seed][k]["seeded"][a][i]))
                if max_path>1e-10 or max_score>1e-12:
                    raise ValueError("independent neural path or official score mismatch")
                checks.append(dict(identity=list(k),family=family,seed=seed,ensembles=len(bundles),exact_hashes=exact,
                                   max_path_delta=max_path,max_score_delta=max_score))
    return checks


def verify_rotamer_noise(rows,programs):
    bykey={controls._window_key(r):r for r in rows}
    selected=probe_keys(rows)
    source={controls._window_key(r):r for r in reg.rot.packed_read(reg.ROT/"forecast.json.gz")["rows"]}
    var,_=reg.rot.restore(reg.read(reg.ROT/"fit.json"))
    exact=0
    for k in selected:
        r=bykey[k]
        if r["family"]!="T03":
            continue
        task=programs[r["task_sha256"]]
        x=np.array(r["prefix"])[None]
        for i,s in enumerate(reg.rot.SEEDS):
            p=controls.decode("T02",dynamics.generate_batch(var,controls.encode("T02",x),noise_for("T03",[r],s,32))[0])
            cdf=circular_passage_cdf(task,x[0],p)
            if not np.array_equal(cdf,source[k]["cdf"]["var21"][i]):
                raise ValueError("changed original rotamer seed or circular CDF")
            exact+=len(cdf)
    return exact


def run_summary(dest,fit):
    started=time.perf_counter()
    cfg,rows,programs,targets=read_inputs(dest)
    keys=set(identities(rows))
    shards,links={},{}
    for seed in SEEDS:
        base=f"neural_{seed}"
        d=reg.read(dest/f"{base}.json")
        p=dest/f"{base}.raw.json.gz"
        if (d["failures"] or d["parents"]!=parents(dest,fit,seed) or d["raw_sha256"]!=digest(p)
                or d["probes_sha256"]!=digest(dest/f"{base}.probes.npz")):
            raise ValueError("seed artifact or fit changed")
        block=reg.rot.packed_read(p)
        indexed={tuple(r["identity"]):r for r in block["rows"]}
        if indexed.keys()!=keys or len(block["rows"])!=len(keys) or block["training_seed"]!=seed:
            raise ValueError("different seed-level denominator")
        shards[seed]=indexed
        links[str(dest/f"{base}.json")]=digest(dest/f"{base}.json")
    checks=native_replay(dest,fit,rows,programs,shards,targets,cfg)
    coverage._write(dest/"replay.json",dict(neural=checks,legacy_var_rotamer_exact_cdf=verify_rotamer_noise(rows,programs),parents=links,failures=[]))
    avg=[]
    for k,row in targets.items():
        scores=dict(row["scores"])
        for arm in ARMS:
            byseed=[]
            for seed in SEEDS:
                score=float(np.mean(shards[seed][k]["seeded"][arm]))
                byseed.append(score)
                scores[f"{arm}_{seed}"]=score
            scores[arm]=float(np.mean(byseed))
        scores["frozen_linear"]=float(np.mean(shards[SEEDS[0]][k]["seeded"]["frozen_linear"]))
        avg.append(dict(identity=list(k),family=row["family"],track=row["track"],cluster=row["cluster"],system=row["system"],
                        event_lead=row["event_lead"],scores=scores))
    summary={}
    for role in sorted({r["track"] for r in avg}):
        summary[role]={}
        for f in reg.FAMILIES:
            group=[r for r in avg if r["family"]==f and r["track"]==role]
            cluster_names=sorted({r["cluster"] for r in group})
            nested=defaultdict(lambda:defaultdict(list))
            for r in group:
                nested[r["cluster"]][r["system"]].append(r)
            expected=set(group[0]["scores"])
            if any(set(r["scores"])!=expected for r in group):
                raise ValueError("unpaired baseline denominator")
            vals={a:np.array([np.mean([np.mean([r["scores"][a] for r in rs]) for rs in nested[c].values()])
                              for c in cluster_names]) for a in sorted(expected)}
            rng=np.random.default_rng(controls.BOOTSTRAP_SEED)
            n=len(cluster_names)
            draws=rng.integers(n,size=(5000,n))
            pairs={}
            comparisons=[("four_multi",b) for b in sorted(expected) if b!="four_multi" and not b.endswith(tuple(str(s) for s in SEEDS))]
            comparisons+= [(a,"frozen_linear") for a in ARMS]
            for a,b in dict.fromkeys(comparisons):
                delta=vals[a]-vals[b]
                pairs[a+"-"+b]=dict(mean=float(delta.mean()),ci95=np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist())
            summary[role][f]=dict(windows=len(group),clusters=n,events=sum(r["event_lead"] is not None for r in group),
                macro={a:float(v.mean()) for a,v in vals.items()},paired=pairs,cluster_names=cluster_names,
                macro_ci95={a:np.quantile(v[draws].mean(axis=1),[.025,.975]).tolist() for a,v in vals.items()})
    reg.rot.packed_write(dest/"combined.json.gz",dict(rows=avg,parents=links))
    coverage._write(dest/"summary.json",dict(roles=summary,combined_sha256=digest(dest/"combined.json.gz"),
        replay_sha256=digest(dest/"replay.json"),settings=links,elapsed_s=time.perf_counter()-started,failures=[]))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("shard","summary"))
    p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--out",type=Path,default=DEST)
    p.add_argument("--fit",type=Path,default=FIT)
    args=p.parse_args()
    start=time.perf_counter()
    try:
        if args.stage=="shard":
            if args.seed is None:
                raise ValueError("choose one frozen training seed")
            shard(args.out,args.fit,args.seed)
        else:
            run_summary(args.out,args.fit)
    except Exception:
        coverage._write(args.out/f"{args.stage}_{args.seed}.{time.time_ns()}.failure.json",
                        dict(error=traceback.format_exc(),elapsed_s=time.perf_counter()-start))
        raise
    print(args.stage,args.seed,time.perf_counter()-start,flush=True)


if __name__=="__main__":
    main()
