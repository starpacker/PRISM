"""Native static binding, prefix-only deployable baseline forecasts, and independent reference scoring."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import traceback

import mdtraj as md
import numpy as np

from prism.v2.benchmark_scores import circular_passage_cdf
from prism.v2.deployment import readout_paths
from prism.v2.labels import circular_initial_core
from prism.v2.operators import execute
from prism.v2.strong_baselines import bind,load_bundle,predict,DIRECT,FAMILY_METHODS
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_evaluate_atlas_neural_memory as original
from scripts import v2_evaluate_deployed_prism as ev
from scripts import v2_evaluate_relational_multistep as multi
from scripts import v2_package_strong_baselines as pkg
from scripts import v2_train_relational_dynamics as one

DEST=pkg.DEST/"verification"
OLD=pkg.PARENT
TRACKS=multi.TRACKS
N=48


def path_hash(arr):
    return sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def freeze():
    DEST.mkdir(parents=True,exist_ok=True)
    if (DEST/"config.json").exists():
        raise FileExistsError(DEST/"config.json")
    paths=(pkg.DEST/"manifest.json",pkg.DEST/"models.joblib",OLD/"prefixes.json.gz",OLD/"targets.json.gz",
        OLD/"combined.json.gz",pkg.SMALL.parent/"raw.json.gz",pkg.BASE/"atlas_multitask_foldwise_t11_v1.raw.json.gz",
        pkg.BASE/"atlas_shared_noise_v1/raw.json.gz",pkg.CTX/"forecast.json.gz",pkg.SIDE/"forecast.json.gz",
        pkg.BASE/"atlas_t04_contact_memory_probe_v1.raw.json.gz",pkg.BASE/"atlas_t11_onset_memory_v1.raw.json.gz",
        ev.DEST/"queries.json.gz",Path(__file__),Path("prism/v2/strong_baselines.py"),
        Path("prism/v2/benchmark_scores.py"),Path("prism/v2/deployment.py"))
    one.save(DEST/"config.json",dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        sources={str(p):one.digest(p) for p in paths},original=one.read(OLD/"config.json")["sample_seeds"],
        checks="verify every bound real PDB and independent alias; generate from registered observed target only using original caller-supplied normal streams; seal forecasts before opening parent future scoring records. Compare original per-seed raw scores/CDFs/hashes where available, per-window method means otherwise. Novel T03 VAR3 independently refit and score without prior score claim.",
        source_audit="the separate native extra_unseen_region canonical-development source is outside training. Use only the registered 21-frame prefixes, physical TaskSpec and PDB at deployment."))


def identity(r):
    return controls._window_key(r)


def native_binding(rows,programs):
    cases=one.read(pkg.SIDE/"config.json")["cases"]
    meta={(c["system"],c["replica"]):c for c in cases if c["track"] in TRACKS}
    topology={}
    cache={}
    out=[]
    for r in rows:
        key=r["system"],r["task_sha256"]
        if key not in cache:
            if r["system"] not in topology:
                ref,top,_=ev.static_data(meta[r["system"],r["replica"]])
                topology[r["system"]]=ref,top
            ref,top=topology[r["system"]]
            t,a,atom_hash=ev.translate(programs[key[1]],ref,top)
            real,alias=bind(t,ref),bind(a,ref)
            if real.family!=alias.family or real.group!=alias.group or real.scale!=alias.scale:
                raise ValueError("equivalent PDB and positional bindings select different physics")
            cache[key]=real
        b=cache[key]
        if (r["family"]!=b.family or (b.family=="T02" and r["kind"]!=b.group)
                or (b.family=="T04" and r["kind"]!=("formation" if b.task.prediction.direction=="below" else "break"))):
            raise ValueError("anonymous static physical task differs from externally registered target")
        out.append(b)
    return out,len(cache)


def raw_result(b,arm,x,prefix):
    if x.paths is None:
        return x.event_probability if x.event_probability is not None else x.onset_cdf
    if b.family=="T02":
        return x.paths
    if b.family=="T03":
        return np.stack([circular_passage_cdf(b.task,h,p) for h,p in zip(prefix,x.paths,strict=True)])
    prob=[]
    for p in x.paths:
        read=readout_paths(b.task,p)
        prob.append(read["event_probability" if b.family=="T04" else "onset_cdf"])
    return np.asarray(prob)


def forecast():
    tick=perf_counter()
    cfg=one.read(OLD/"config.json")
    data=multi.unpack(OLD/"prefixes.json.gz")
    rr=data["rows"]
    bundle=load_bundle(pkg.DEST)
    bound,n_bind=native_binding(rr,data["programs"])
    group=defaultdict(list)
    for i,b in enumerate(bound):
        group[b.family,b.group,b.task.prediction.direction,b.scale].append(i)
    folder=DEST/"forecast_chunks"
    folder.mkdir(exist_ok=True)
    times=defaultdict(float)
    chunks=[]
    total=0
    for ids in group.values():
        for start in range(0,len(ids),N):
            ix=ids[start:start+N]
            rows=[rr[i] for i in ix]
            b=bound[ix[0]]
            f=b.family
            h=np.asarray([r["prefix"] for r in rows])
            noises=[original.noise_for(f,rows,s,cfg["draws"][f]) for s in cfg["sample_seeds"][f]]
            values,hashes={},{}
            for a in FAMILY_METHODS[f]:
                read=[];sign=[]
                for z in ([None] if a in DIRECT else noises):
                    t=perf_counter()
                    output=predict(bundle,b,a,h,**({} if z is None else dict(innovations=z)))
                    times[f+"/"+a]+=perf_counter()-t
                    result=raw_result(b,a,output,h)
                    read.append(result)
                    sign.append([path_hash(v) for v in (result if output.paths is None else output.paths)])
                values[a]=np.stack(read)
                hashes[a]=sign
                total+=len(ix)*len(read)
            path=folder/f"{len(chunks)}.npz"
            np.savez(path,**values)
            chunks.append(dict(indices=ix,kind=f,hashes=hashes,file_sha256=one.digest(path)))
    multi.pack(DEST/"forecast.json.gz",dict(groups=chunks,window_inputs=len(rr),distinct_static_bindings=n_bind,
        window_method_seeds=total,seconds=perf_counter()-tick,generation_or_direct_seconds=times,
        manifest_sha256=one.digest(pkg.DEST/"manifest.json"),has_future_inputs=False))


def archival():
    targets=multi.unpack(OLD/"targets.json.gz")["rows"]
    combined={tuple(r["identity"]):r for r in multi.unpack(OLD/"combined.json.gz")["rows"]}
    joint={identity(r):r for r in multi.unpack(pkg.BASE/"atlas_multitask_foldwise_t11_v1.raw.json.gz")["rows"]}
    sh={identity(r):r for r in multi.unpack(pkg.BASE/"atlas_shared_noise_v1/raw.json.gz")}
    small={identity(r):r for r in multi.unpack(pkg.SMALL.parent/"raw.json.gz")["rows"]}
    r_c={tuple(r["key"]):r for r in multi.unpack(pkg.CTX/"forecast.json.gz")["rows"]}
    side={identity(r):r for r in multi.unpack(pkg.SIDE/"forecast.json.gz")["rows"] if r["initial_basin"] is not None}
    r4={identity(r):r for r in multi.unpack(pkg.BASE/"atlas_t04_contact_memory_probe_v1.raw.json.gz")["rows"]}
    r11={identity(r):r for r in multi.unpack(pkg.BASE/"atlas_t11_onset_memory_v1.raw.json.gz")}
    return targets,combined,joint,sh,small,r_c,side,r4,r11


def scores(p,f,future,event):
    if f=="T02":
        from scripts.v2_train_relational_multistep import path_loss
        return np.stack([path_loss("torsion",v,future,np.ones(len(future))) for v in p])
    if f=="T04":
        return (p-np.array([a is not None for a in event])[None,:])**2
    lead=np.array([50 if a is None else a for a in event])
    return ((p-(np.arange(1,50)>=lead[:,None])[None])**2).mean(axis=-1)


def evaluate():
    saved=multi.unpack(DEST/"forecast.json.gz")
    targets,combined,joint,shared,small,context,side,r4,r11=archival()
    rows=multi.unpack(OLD/"prefixes.json.gz")["rows"]
    errors=defaultdict(lambda:dict(windows=0,max_score_error=0.,max_seeded_score_error=0.,
        max_forecast_error=0.,reference_forecast_values=0,reference_seeded_scores=0,reference_scores=0,exact_path_hashes=0,
        reference_path_hashes=0))
    scored=[dict(**{k:r[k] for k in ("system","cluster","track","replica","query","origin","family")},scores={},seeded={}) for r in rows]
    for j,group in enumerate(saved["groups"]):
        ix=group["indices"]; f=group["kind"]
        p=DEST/"forecast_chunks"/f"{j}.npz"
        if one.digest(p)!=group["file_sha256"]:
            raise ValueError("frozen baseline forecast changed before scoring")
        future=np.stack([targets[i]["future"] for i in ix])
        event=[targets[i]["event_lead"] for i in ix]
        with np.load(p) as vals:
            for a in FAMILY_METHODS[f]:
                result=vals[a]
                loss=scores(result,f,future,event)
                e=errors[f+"/"+a]
                for pos,i in enumerate(ix):
                    row=rows[i]; k=identity(row)
                    if k!=identity(targets[i]):
                        raise ValueError("inconsistent frozen labels")
                    truth=targets[i]["scores"]
                    old_mean=None;old_seed=None;old_read=None
                    if a=="var21":
                        old_mean=truth["var21" if f=="T03" else "target_history_var"]
                        if f=="T03": old_read=side[k]["cdf"]["var21"]
                        elif "target_history_var" in joint[k]["seeded"]:
                            old_seed=joint[k]["seeded"]["target_history_var"]
                    elif a=="same_h_var":
                        if f!="T03": old_seed=small[k]["action_scores"]["target_long"]
                    elif a=="target_ema":
                        s=context[tuple(row[h] for h in ("system","replica","origin","query"))]
                        old_read=s["cdf"][a]
                        e["reference_path_hashes"]+=len(s["digests"][a])
                        e["exact_path_hashes"]+=sum(h==v[pos] for h,v in zip(s["digests"][a],group["hashes"][a],strict=True))
                        old_mean=truth[a]
                    elif a=="rolling_target":
                        old_seed=joint[k]["seeded"]["target_stream"]
                        old_mean=truth[a]
                    elif a=="linear_typed_noise":
                        old_seed=shared[k]["seeded"]["shared_drift_family_noise"]
                        old_mean=truth[a]
                    elif a.startswith("four_multi_"):
                        old_mean=combined[k]["scores"][a]
                    elif f=="T03":
                        old_read=side[k]["cdf"][a]
                        old_mean=truth[a]
                    elif f=="T04":
                        old_read=[r4[k]["probabilities"][a]]
                        old_mean=truth[a]
                    else:
                        old_read=r11[k]["cdf"][a]
                        old_mean=r11[k]["scores"][a]
                    e["windows"]+=1
                    seeded=loss[:,pos]
                    score=float(seeded.mean())
                    scored[i]["seeded"][a]=seeded.tolist()
                    scored[i]["scores"][a]=score
                    if old_mean is not None:
                        e["reference_scores"]+=1
                        e["max_score_error"]=max(e["max_score_error"],abs(score-old_mean))
                    if old_seed is not None:
                        e["reference_seeded_scores"]+=len(old_seed)
                        e["max_seeded_score_error"]=max(e["max_seeded_score_error"],float(np.max(np.abs(seeded-old_seed))))
                    if old_read is not None:
                        delta=np.asarray(old_read)-result[:,pos]
                        e["reference_forecast_values"]+=delta.size
                        e["max_forecast_error"]=max(e["max_forecast_error"],float(np.max(np.abs(delta))))
    fails={k:v for k,v in errors.items() if max(v[h] for h in ("max_score_error","max_seeded_score_error","max_forecast_error"))>1e-9}
    counts=Counter(r["family"] for r in scored)
    if counts!=Counter(T02=962,T03=2961,T04=962,T11=962):
        raise ValueError("incorrect portable baseline coverage")
    multi.pack(DEST/"scored.json.gz",dict(rows=scored,forecast_sha256=one.digest(DEST/"forecast.json.gz")))
    summaries={}
    for f in FAMILY_METHODS:
        for t in TRACKS:
            block=[r for r in scored if r["family"]==f and r["track"]==t]
            if f=="T02":
                for r in block:
                    r["scores"]["four_multi"]=float(np.mean([r["scores"][a] for a in FAMILY_METHODS[f] if a.startswith("four_multi_")]))
            summaries[f"{t}/{f}"]={a:ev.compare_group(block,a,"var21") for a in block[0]["scores"]}
    one.save(DEST/"summary.json",dict(counts=counts,errors=errors,tracks=summaries,failures=fails))
    if fails:
        raise ValueError("baseline parity failures: "+str({k:[v["max_score_error"],v["max_seeded_score_error"],v["max_forecast_error"]] for k,v in fails.items()}))


def new_pdb():
    bundle=load_bundle(pkg.DEST)
    cfg,qs,_=ev.inputs()
    job,=[j for j in ev.case_jobs() if j[0]["track"]=="extra_unseen_region"]
    case,rows,programs=job
    ref,top,xtc=ev.static_data(case)
    if case["cluster"] in one.read(pkg.DEST/"manifest.json")["train_clusters"]:
        raise ValueError("fresh native source overlaps training")
    out=[]
    with md.open(str(xtc)) as reader:
        for i,r in rows:
            prefix,clock=ev.raw_window(reader,ref,r["origin"]-20,21)
            task,alias,_=ev.translate(programs[r["task_sha256"]],ref,top)
            b=bind(task,ref)
            other=bind(alias,ref)
            x=execute(task.observable,prefix)
            if not np.array_equal(x,execute(alias.observable,prefix)):
                raise ValueError("new-PDB alias changed physical observable")
            for a in FAMILY_METHODS[b.family]:
                z=original.noise_for(b.family,[r],cfg["sample_seeds"][b.family][0],32)
                first=predict(bundle,b,a,x,innovations=z).paths
                second=predict(bundle,other,a,x,innovations=z).paths
                if not np.array_equal(first,second):
                    raise ValueError("prediction depended on query spelling or case identity")
                out.append(dict(system=r["system"],index=i,query=r["query"],arm=a,origin=r["origin"],frames=len(x),
                    wall_clock_ns=[float(clock[0]),float(clock[-1])],paths=list(first.shape),sha256=path_hash(first)))
    one.save(DEST/"new_development_pdb.json",dict(source=case,checks=out,confirmation=False,reference_future_reads=0))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","forecast","score","new"))
    a=p.parse_args()
    try:
        inputs = DEST/"config.json"
        if a.stage != "freeze" and (DEST/"score.config.json").is_file():
            inputs = DEST/"score.config.json"
        sources = {} if a.stage == "freeze" else one.read(inputs)["sources"]
        if a.stage in ("forecast", "new"):
            sources.pop(str(DEST/"forecast.json.gz"), None)
        if any(one.digest(Path(k))!=v for k,v in sources.items()):
            raise ValueError("a frozen baseline verification source changed")
        {"freeze":freeze,"forecast":forecast,"score":evaluate,"new":new_pdb}[a.stage]()
    except Exception:
        if DEST.exists():
            one.save(DEST/f"{a.stage}.failure.json",dict(traceback=traceback.format_exc()))
        raise
