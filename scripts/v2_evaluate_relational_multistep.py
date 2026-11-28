"""Independent native fixed-representation comparison after locking the R1 multistep models."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import inspect
import json
from pathlib import Path
import subprocess
from time import perf_counter
import traceback

import mdtraj as md
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from prism.v2.operators import execute
from prism.v2.relational_dynamics import generate_paths,load_model
from scripts import v2_evaluate_deployed_prism as ev
from scripts import v2_train_relational_dynamics as one
from scripts import v2_train_relational_multistep as fit

DEST=fit.DEST/"fixed_development"
TRACKS=("validation_replica","validation_replica_3","validation_protein")
FAMILIES=("T02","T04","T11")
ARMS=("one","noise","message","multi")
REFS=("persistence","target_history_var","space_rolling_fixed","rolling_target","four_multi")
BATCH=24


def pack(path,x):
    with gzip.GzipFile(str(path),"wb",mtime=0) as stream:
        stream.write(json.dumps(x,separators=(",",":"),allow_nan=False).encode())


def unpack(path):
    with gzip.open(path,"rt") as stream:
        return json.load(stream)


def model_path(arm,seed):
    return fit.DEST/(f"seed_{seed}.json" if arm=="multi" else f"{arm}_{seed}.json")


def sources():
    ps=[Path(__file__),fit.DEST/"config.json",Path(fit.__file__),ev.DEST/"config.json",ev.DEST/"queries.json.gz",
        Path("prism/v2/relational_dynamics.py"),ev.DEST/"scored.json.gz",
        *(model_path(a,s) for a in ARMS for s in fit.SEEDS)]
    return {str(p):one.digest(p) for p in ps}


def jobs():
    return [j for j in ev.case_jobs() if j[0]["track"] in TRACKS]


def freeze():
    DEST.mkdir(parents=True,exist_ok=True)
    if (DEST/"config.json").exists():
        raise FileExistsError(DEST/"config.json")
    cfg,q,_=ev.inputs()
    rows=[r for r in q["rows"] if r["track"] in TRACKS]
    counts=Counter((r["family"],r["track"]) for r in rows)
    if len(rows)!=2886 or any([counts[f,t] for t in TRACKS]!=[226,240,496] for f in FAMILIES):
        raise ValueError("requires the registered full common development population")
    calls=(ev.innovations,ev.static_data,ev.raw_window,ev.translate,ev.reference_case,ev.compare_group)
    one.save(DEST/"config.json",dict(schema="prism-relational-multistep-native-evaluation-v2",
        commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),sources=sources(),
        functions={f.__name__:sha256(inspect.getsource(f).encode()).hexdigest() for f in calls},
        counts={t:counts["T02",t] for t in TRACKS},arms=ARMS,references=REFS,training_seeds=fit.SEEDS,
        mc_seeds=cfg["sample_seeds"],draws=cfg["draws"],layouts=fit.LAYOUTS,physical_step_ns=.1,
        horizon_ns=5.,observation_ns=2., readout="strict original directed T04 terminal Brier and T11 CDF Brier; T02 circular chord energy on all leads from draws using sorted pair term",
        tested="multi minus same-initialization one for each layout. Decompose into noise/message changes, mixed minus singleton only as representation diagnostic; print frozen legal references and actual state costs.",
        bootstrap="5000 paired canonical cluster resamples, separately by replica and unseen track, average all three train and three MC seed scores before inference; no development stage model selection.",
        replay="regenerate one original source per track from raw W21, all three families, both layouts, three training seeds; verify all generated physical path hashes at first MC seed for one/multi."))


def project(job):
    c,group,programs=job
    ref,top,xtc=ev.static_data(c)
    by_origin=defaultdict(list)
    for i,r in group:
        by_origin[r["origin"]].append((i,r))
    blue={}
    res=[]
    with md.open(str(xtc)) as reader:
        for origin,items in by_origin.items():
            obs,clock=ev.raw_window(reader,ref,origin-20,21)
            for i,r in items:
                sig=r["task_sha256"]
                if sig not in blue:
                    task,alias,target_support=ev.translate(programs[sig],ref,top)
                    aux,support=fit.fixed_nodes(task,ref)
                    ns=(task.observable,*aux)
                    blue[sig]=(task,ns,support,[float(execute(n,ref)[0]) for n in ns],target_support)
                task,ns,support,refs,ts=blue[sig]
                physical=np.stack([execute(n,obs) for n in ns],axis=-1)
                if sha256(physical[:,0].astype("<f8").tobytes()).hexdigest()!=r["native_prefix_sha256"]:
                    raise ValueError("prefix differs from independent ATLAS native benchmark")
                res.append((dict(r,index=i,aux_atoms=support,kinds=[n.op for n in ns],references=refs,target_support=ts,
                    threshold=task.prediction.threshold,direction=task.prediction.direction,dwell=task.dwell_frames,
                    clock_ns=[float(clock[0]),float(clock[-1])]),physical))
    return res


def prepare(workers):
    tick=perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        records=sorted((r for batch in pool.map(project,jobs()) for r in batch),key=lambda r:r[0]["index"])
    if len(records)!=2886 or len({r["index"] for r,x in records})!=len(records):
        raise ValueError("missing or duplicated development prefix")
    np.savez_compressed(DEST/"prefixes.npz",physical=np.stack([x for r,x in records]))
    pack(DEST/"registry.json.gz",dict(rows=[r for r,x in records],physical_sha256=one.digest(DEST/"prefixes.npz"),
        seconds=perf_counter()-tick))


def readout(f,p,rows):
    if f=="T02":
        return np.ascontiguousarray(p)
    thresh=np.asarray([r["threshold"] for r in rows])[:,None,None]
    above=np.asarray([r["direction"]=="above" for r in rows])[:,None,None]
    state=np.where(above,p>thresh,p<thresh)
    if len({r["dwell"] for r in rows})!=1:
        raise ValueError("unexpected mixed confirmation durations")
    onsets=sliding_window_view(state,rows[0]["dwell"],axis=-1).all(axis=-1)
    return onsets.any(axis=-1).mean(axis=1) if f=="T04" else np.logical_or.accumulate(onsets,axis=-1).mean(axis=1)


def weighted_seeds(y):
    return float(np.mean(y))


def duties(rows):
    groups=defaultdict(list)
    for pos,r in enumerate(rows):
        groups[r["family"],r["dwell"]].append(pos)
    return [(f,idx[i:i+BATCH]) for (f,_),idx in sorted(groups.items()) for i in range(0,len(idx),BATCH)]


def forecast_seed(seed):
    cfg=one.read(DEST/"config.json")
    reg=unpack(DEST/"registry.json.gz")
    if reg["physical_sha256"]!=one.digest(DEST/"prefixes.npz"):
        raise ValueError("changed registered input projections")
    with np.load(DEST/"prefixes.npz") as file:
        data=file["physical"]
    allrows=reg["rows"]
    models={a:load_model(model_path(a,seed)) for a in ARMS}
    params={a:one.read(model_path(a,seed)) for a in ARMS}
    sub=DEST/f"forecasts_{seed}"
    sub.mkdir(exist_ok=True)
    parts=[]
    start=perf_counter()
    gen_s=0.
    for num,(f,ix) in enumerate(duties(allrows)):
        rows=[allrows[i] for i in ix]
        obs=data[ix]
        refs=np.asarray([r["references"] for r in rows])
        z=[ev.innovations(rows,f,s, cfg["draws"][f],3) for s in cfg["mc_seeds"][f]]
        values={}
        digest_bank={}
        aliases={}
        for l in fit.LAYOUTS:
            h=fit.lengths(f,l)
            kernels={}
            for a in ARMS:
                signature=(params[a]["sigma"],(params[a]["message"] if l=="mixed" else 0.))
                name=f"{l}_{a}"
                if signature in kernels:
                    aliases[name]=kernels[signature]
                    continue
                kernels[signature]=name
                read=[]
                hashes=[]
                for stream in z:
                    tick=perf_counter()
                    path=generate_paths(models[a],rows[0]["kinds"][:len(h)],[obs[:,-m:,j] for j,m in enumerate(h)],
                        list(refs.T[:len(h)]),innovations=stream[...,:len(h)])
                    gen_s+=perf_counter()-tick
                    hashes.append([sha256(np.ascontiguousarray(p).tobytes()).hexdigest() for p in path])
                    read.append(readout(f,path[...,0],rows))
                values[name]=np.asarray(read)
                digest_bank[name]=hashes
        out=sub/f"chunk_{num}.npz"
        # Float64 native path values are kept through independent scoring.
        np.savez(out,**values)
        parts.append(dict(chunk=num,family=f,positions=ix,aliases=aliases,full_path_sha256=digest_bank,
                          readout_sha256=one.digest(out)))
    pack(DEST/f"forecast_{seed}.json.gz",dict(seed=seed,parts=parts,gen_s=gen_s,
         elapsed_s=perf_counter()-start,draws=cfg["draws"]))
    print("sealed model forecasts",seed,round(gen_s,2),flush=True)


def score(workers):
    cfg=one.read(DEST/"config.json")
    registry=unpack(DEST/"registry.json.gz")["rows"]
    banks=[unpack(DEST/f"forecast_{seed}.json.gz") for seed in fit.SEEDS]
    seals={str(seed):one.digest(DEST/f"forecast_{seed}.json.gz") for seed in fit.SEEDS}
    one.save(DEST/"forecast_seal.json",dict(forecast_manifests=seals,registry_sha256=one.digest(DEST/"registry.json.gz")))
    # Reference futures enter only after all seed and layout forecasts have been materialized and sealed.
    with ProcessPoolExecutor(workers) as pool:
        truths={i:(h,f,e) for group in pool.map(ev.reference_case,jobs()) for i,h,f,e in group}
    previous={r["index"]:r for r in unpack(ev.DEST/"scored.json.gz")["rows"] if r["track"] in TRACKS}
    scored=[dict(r,scores={k:previous[r["index"]]["scores"][k] for k in REFS if k in previous[r["index"]]["scores"]},
        seeded=defaultdict(dict)) for r in registry]
    for bank in banks:
        seed=bank["seed"]
        for part in bank["parts"]:
            ix,f=part["positions"],part["family"]
            rr=[registry[i] for i in ix]
            future=np.stack([truths[r["index"]][1] for r in rr])
            evs=[truths[r["index"]][2] for r in rr]
            if any(r["query"]!=previous[r["index"]]["query"] or e!=previous[r["index"]]["event_lead"] or
                sha256(truths[r["index"]][0].astype("<f8").tobytes()).hexdigest()!=r["native_prefix_sha256"] for r,e in zip(rr,evs,strict=True)):
                raise ValueError("independent future truth or prefix diverged from original benchmark")
            p=DEST/f"forecasts_{seed}"/f"chunk_{part['chunk']}.npz"
            if one.digest(p)!=part["readout_sha256"]:
                raise ValueError("forecast payload changed")
            with np.load(p) as saved:
                for name in [f"{l}_{a}" for l in fit.LAYOUTS for a in ARMS]:
                    actual=part["aliases"].get(name,name)
                    prediction=saved[actual]
                    vals=[]
                    for read in prediction:
                        if f=="T02":
                            loss=fit.path_loss("torsion",read,future,np.ones(len(rr)))
                        elif f=="T04":
                            loss=(read-np.asarray([e is not None for e in evs]))**2
                        else:
                            leads=np.arange(1,50)
                            loss=((read-(leads[None]>=np.asarray([50 if e is None else e for e in evs])[:,None]))**2).mean(axis=-1)
                        vals.append(loss)
                    per_window=np.asarray(vals).T
                    for pos,values in zip(ix,per_window,strict=True):
                        scored[pos]["seeded"][name][str(seed)]=values.tolist()
    for r in scored:
        for name,by_seed in r["seeded"].items():
            r["scores"][name]=float(np.mean(list(by_seed.values())))
        # Separate implementation of the same single-target, one-step baseline.
        expected=previous[r["index"]]["scores"]["target_only"]
        if abs(r["scores"]["single_one"]-expected)>2e-9:
            raise ValueError(f"same-prefix fixed-target baseline mismatch at {r['index']}, {r['scores']['single_one']}, {expected}")
    pack(DEST/"scored.json.gz",dict(rows=scored,seal_sha256=one.digest(DEST/"forecast_seal.json")))
    summary={}
    for track in TRACKS:
        summary[track]={}
        for f in FAMILIES:
            subset=[r for r in scored if r["track"]==track and r["family"]==f]
            comparisons={f"{l}_{a}-minus-{l}_one": ev.compare_group(subset,f"{l}_{a}",f"{l}_one") for l in fit.LAYOUTS for a in ("multi","noise","message")}
            comparisons.update({f"mixed_{a}-minus-single_{a}":ev.compare_group(subset,f"mixed_{a}",f"single_{a}") for a in ARMS})
            comparisons.update({f"{l}_multi-minus-{b}":ev.compare_group(subset,f"{l}_multi",b) for l in fit.LAYOUTS for b in REFS})
            summary[track][f]=comparisons
    one.save(DEST/"summary.json",dict(cells=summary,gen_s={str(r["seed"]):r["gen_s"] for r in banks},
        elapsed_s={str(r["seed"]):r["elapsed_s"] for r in banks},score_sha256=one.digest(DEST/"scored.json.gz"),failures=[]))


def replay():
    cfg=one.read(DEST/"config.json")
    reg=unpack(DEST/"registry.json.gz")["rows"]
    lookup={r["index"]:i for i,r in enumerate(reg)}
    banks={s:unpack(DEST/f"forecast_{s}.json.gz")["parts"] for s in fit.SEEDS}
    selected={}
    for job in jobs():
        selected.setdefault(job[0]["track"],job)
    checks=[]
    for track,job in selected.items():
        first={}
        for (r,x) in project(job):
            first.setdefault(r["family"],(r,x))
        for f,(r,x) in first.items():
            i=lookup[r["index"]]
            z=ev.innovations([r],f,cfg["mc_seeds"][f][0],cfg["draws"][f],3)
            for seed,parts in banks.items():
                part=next(p for p in parts if i in p["positions"])
                j=part["positions"].index(i)
                for l in fit.LAYOUTS:
                    h=fit.lengths(f,l)
                    for a in ("one","multi"):
                        m=load_model(model_path(a,seed))
                        path=generate_paths(m,r["kinds"][:len(h)],[x[-v:,k] for k,v in enumerate(h)],
                            r["references"][:len(h)],innovations=z[...,:len(h)])
                        name=f"{l}_{a}"
                        actual=part["aliases"].get(name,name)
                        signature=sha256(path[0].tobytes()).hexdigest()
                        if signature!=part["full_path_sha256"][actual][0][j]:
                            raise ValueError("independently regenerated full physical path hash differs")
                        checks.append(dict(track=track,family=f,index=r["index"],layout=l,arm=a,seed=seed,path_sha256=signature))
    one.save(DEST/"replay.json",dict(checks=checks,failures=[]))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","prepare","forecast","score","replay"))
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    if a.stage=="freeze":
        freeze()
        return
    if one.read(DEST/"config.json")["sources"]!=sources():
        raise ValueError("frozen evaluation sources changed")
    try:
        if a.stage=="prepare":
            prepare(a.workers)
        elif a.stage=="forecast":
            with ProcessPoolExecutor(a.workers) as pool:
                list(pool.map(forecast_seed,fit.SEEDS))
        elif a.stage=="score":
            score(a.workers)
        else:
            replay()
    except Exception:
        one.save(DEST/f"{a.stage}.failure.json",dict(stage=a.stage,traceback=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
