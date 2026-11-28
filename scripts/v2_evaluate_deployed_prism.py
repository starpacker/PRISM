"""Freeze ATLAS common origins and a new source/region before scoring deployed PRISM."""

from argparse import ArgumentParser
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
import os
import pickle
import tempfile
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib

import mdtraj as md
import numpy as np
from Bio.SeqUtils import seq1

from prism.v2.taskspec import parse_task
from scripts import v2_freeze_atlas_confirmation as roster
from scripts.v2_benchmark_task_coverage import _write
from scripts.v2_replay_t03_taskspec import digest,json_file,rows_file
from scripts.v2_benchmark_atlas_rotamer import packed_write

BASE=Path("results/benchmark")
DEST=BASE/"deployed_prism_atlas_v1"
PRIOR=BASE/"atlas_neural_memory_eval_v1"
SOURCES=BASE/"atlas_t03_rotamer_v1/config.json"
CAPS={"T02":6,"T04":4,"T11":4}
EXTRA_SEED=20270111
TRAIN_SEEDS=(20261231,20270101,20270102)


def key(r):
    return r["system"],r["replica"],r["origin"],r["query"]


def targets_for_extra(top):
    residues=list(top.residues)
    names=[Counter(a.name for a in r.atoms) for r in residues]
    eligible=[j for j in range(1,len(residues)) if residues[j].chain==residues[j-1].chain and names[j-1]["C"]==1 and
              all(names[j][k]==1 for k in ("N","CA","C"))]
    if len(eligible)<4: raise ValueError("insufficient static phi support")
    tasks=[]
    for num in (1,3):
        j=eligible[len(eligible)*num//4]
        atoms=[(j-1,"C"),(j,"N"),(j,"CA"),(j,"C")]
        operands={p:dict(op="center",select={"residues":[r],"names":[n]}) for p,(r,n) in zip("abcd",atoms,strict=True)}
        tasks.append(dict(id=f"new_region_phi_{j}",observable=dict(op="torsion",**operands),prediction=dict(
            type="path",horizon_ns=5,unit="rad"),protocol=dict(observed_history_ns=2,stride_ns=.1)))
    return tasks


def new_source(root):
    rows=json_file(Path("data/splits/global_canonical.json"))["systems"]
    used,_,_=roster.exposure(rows)
    # A fresh validation system must not share a source accession, cluster or exact sequence with protected sources.
    blocked=[r for r in rows if r["split"]!="validation" or r["cluster"] in used]
    keys=lambda r:(r["cluster"],r["system"][:4].lower(),r["seq_hash"])
    clusters,pdbs,seqs=map(set,zip(*(keys(r) for r in blocked),strict=True))
    options=[r for r in rows if r["dataset"]=="ATLAS" and r["split"]=="validation" and 50<=r["n_residues"]<=160 and
             r["cluster"] not in clusters and r["system"][:4].lower() not in pdbs and r["seq_hash"] not in seqs]
    options.sort(key=lambda r:sha256(f"{EXTRA_SEED}|{r['system']}".encode()).digest())
    if not options: raise ValueError("no fresh validation source outside frozen source exclusions")
    # Entirely static selection. Local trajectory availability affects admission; its scores never do.
    for r in options:
        s=r["system"]
        pdb=Path(s)/f"{s}.pdb"
        xtc=Path(s)/f"{s}_prod_R1_fit.xtc"
        if not (root/pdb).is_file() or not (root/xtc).is_file(): continue
        top=md.load_pdb(str(root/pdb)).top
        seq="".join(seq1(res.name) for res in top.residues)
        if sha256(seq.encode()).hexdigest()!=r["seq_hash"]: raise ValueError("new static protein sequence changed")
        tasks=targets_for_extra(top)
        stat=(root/xtc).stat()
        return (dict(system=s,cluster=r["cluster"],seq_hash=r["seq_hash"],replica=1,track="extra_unseen_region",
                pdb=str(pdb),pdb_sha256=digest(root/pdb),xtc=str(xtc),
                xtc_stat=dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns)),
                tasks,len(options))
    raise ValueError("no eligible native R1 source")


def register():
    root=Path(tomllib.loads(Path("configs/local.toml").read_text())["paths"]["atlas"])
    archive=rows_file(PRIOR/"prefixes.json.gz")
    prior=json_file(PRIOR/"config.json")
    based={ (c["system"],c["replica"]):c for c in json_file(SOURCES)["cases"] if c["track"]!="train"}
    rows=[]; programs={}; cases={}
    for r in archive["rows"]:
        if r["family"] not in CAPS: continue
        rr={k:v for k,v in r.items() if k!="prefix"}
        program=archive["programs"][r["task_sha256"]]
        if parse_task(program).hash!=r["task_sha256"]:raise ValueError("changed canonical task")
        rr["native_prefix_sha256"]=sha256(np.asarray(r["prefix"],dtype="<f8").tobytes()).hexdigest()
        rows.append(rr)
        programs[r["task_sha256"]]=program
        c=based[r["system"],r["replica"]]
        cases[r["system"],r["replica"]]={k:v for k,v in c.items() if k!="queries"}
    count=Counter((r["track"],r["family"]) for r in rows)
    origins=defaultdict(set)
    for r in rows:origins[r["system"],r["replica"],r["origin"]].add(r["family"])
    if len(origins)!=962 or len(rows)!=2886 or any(v!=set(CAPS) for v in origins.values()):
        raise ValueError("frozen common denominator changed")
    if any(count[track,f]!=n for track,n in (("validation_protein",496),("validation_replica",226),("validation_replica_3",240))
           for f in CAPS): raise ValueError("changed track counts")
    extra,tasks,n_options=new_source(root)
    cases[extra["system"],1]=extra
    for raw in tasks:
        task=parse_task(raw)
        programs[task.hash]=task.raw
        for origin in range(20,951,71):
            rows.append(dict(system=extra["system"],cluster=extra["cluster"],track=extra["track"],replica=1,origin=origin,
                query=task.id,family="T02",kind="phi",task_sha256=task.hash,physical_scale=1.))
    spec=dict(schema="prism-native-deployment-common-atlas-v1",scope="development only",caps=CAPS,width=21,steps=50,
        stride_ns=.1,train_seeds=TRAIN_SEEDS,sample_seeds={f:prior["sample_seeds"][f] for f in CAPS},
        draws={f:prior["draws"][f] for f in CAPS},bootstrap=5000,bootstrap_seed=20261202,
        selection="registered common-window queries. New validation protein: hashed by seed 20270111 after excluding used clusters, "
           "PDB accessions, sequence digests and non-validation splits; 50..160 residues. Static one-quarter and three-quarter "
           "phi sites; fixed 14 non-overlapping 21+50-frame windows per site, independent of their outcomes.",
        additional_pool_size=n_options,additional_system=extra["system"],common_origins=962,new_origins=14,original_rows=2886,new_rows=28,
        fixed_controls="recompute fixed target-only using the same dynamics and cap. Retain earlier published persistence, "
           "VAR21, target-stream, fixed-space/fixed-memory, direct-task controls and four-task neural model on exact common keys.",
        arms="own, target_only, both alternative descriptions at common origins. For extra phi sites use the other static phi site as donor. "
            "True physical target is never replaced. Shared cap and W, physical target readout, noise and horizons held fixed. "
            "Report actual H and state scalars and the equal-realized-budget subset for swap comparisons.",
        units="T02 circular energy; T04 dwell-2 terminal event Brier; T11 49-lead first-onset CDF Brier. No pooling of the three error scales.",
        statistics="mean sampling seeds per window, mean all 3 dynamics fits; equal-weight windows within proteins and equal clusters per track. "
            "5000 paired cluster bootstrap, pointwise intervals. New protein descriptive only.",
        integrity="serial mapping and path digest for own; re-express as equivalent positional selectors and rename task; "
            "native isolated prefix-only replay before reference. Use typed physical output column 0. Freeze all projections/predictions before native reference pass.",
        source_files={str(p):digest(p) for p in (PRIOR/"config.json",PRIOR/"prefixes.json.gz",PRIOR/"registry.json",SOURCES,
            Path("data/splits/global_canonical.json"))},registered_by_track={t:sum(1 for r in rows if r["track"]==t) for t in sorted({r["track"] for r in rows})},
        systems=list(cases.values()),source_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    _write(DEST/"config.json",spec)
    packed_write(DEST/"queries.json.gz",dict(rows=rows,programs=programs,config_sha256=digest(DEST/"config.json")))


POLICY = BASE/"atlas_open_progressive_v1/fit.json"
MODELS = BASE/"atlas_relational_dynamics_v1"
CACHE = Path(os.environ.get("PRISM_DEPLOYMENT_CACHE","/tmp/prism_deployed_atlas_v1"))


def inputs():
    cfg=json_file(DEST/"config.json")
    q=rows_file(DEST/"queries.json.gz")
    if q["config_sha256"]!=digest(DEST/"config.json"):
        raise ValueError("deployment registration differs from the frozen queries")
    groups=defaultdict(list)
    for i,r in enumerate(q["rows"]):
        groups[r["system"],r["replica"]].append((i,r))
    return cfg,q,groups


def source_root():
    return Path(tomllib.loads(Path("configs/local.toml").read_text())["paths"]["atlas"])


def raw_window(reader,reference,start,width):
    # ATLAS local native clock is 10 ps. Read just the 100-ps registered grid.
    reader.seek(int(start*10))
    xyz,times,_,_=reader.read(n_frames=width,stride=10)
    times=times.astype(float)/1000
    if len(times)!=width or not np.allclose(times,.1*(start+np.arange(width)),rtol=0,atol=1e-6):
        raise ValueError("inconsistent registered/native ATLAS clock")
    return replace(reference,xyz_nm=xyz.astype(float)),times


def translate(raw,reference,top):
    from prism.v2.query_projector import _operand_supports
    old=parse_task(raw)
    official=deepcopy(raw)
    alias=deepcopy(raw)
    alias["id"]="positional/"+old.id
    for operand,item in raw["observable"].items():
        if not isinstance(item,dict) or "select" not in item:
            continue
        pos,=item["select"]["residues"]
        residue=top.residue(pos)
        chain=str(reference.chain_id[next(residue.atoms).index])
        within=list(residue.chain.residues).index(residue)
        official["observable"][operand]["select"].update(chains=[chain],residues=[int(residue.resSeq)])
        sel=alias["observable"][operand]["select"]
        del sel["residues"]
        sel.update(chains=[chain],positions=[within])
    old_reference=replace(reference,residue_index=np.asarray([a.residue.index for a in top.atoms]))
    support=tuple(_operand_supports(old.observable,old_reference))
    t,a=parse_task(official),parse_task(alias)
    if any(tuple(_operand_supports(x.observable,reference))!=support for x in (t,a)):
        raise ValueError("author numbering or positional alias changed frozen operand atom identities")
    return t,a,sha256(json.dumps(support).encode()).hexdigest()


def static_data(case):
    from prism.v2.deployment import structure_from_pdb
    root=source_root()
    pdb,xtc=root/case["pdb"],root/case["xtc"]
    stat=xtc.stat()
    if digest(pdb)!=case["pdb_sha256"] or dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns)!=case["xtc_stat"]:
        raise ValueError("frozen native source changed")
    ref=structure_from_pdb(pdb)
    top=md.load_pdb(str(pdb)).top
    if sha256("".join(seq1(r.name) for r in top.residues).encode()).hexdigest()!=case["seq_hash"]:
        raise ValueError("protein differs from registration")
    return ref,top,xtc


def physical_signature(p):
    h=sha256()
    h.update(json.dumps([list(p.kinds),list(p.retained_frames)]).encode())
    for x in (*p.histories,*p.references):
        h.update(np.asarray(x,dtype="<f8").tobytes())
    return h.hexdigest()


def data_file(case,stage,suffix):
    return CACHE/stage/f"{case['system']}_{case['replica']}.{suffix}"


def audit_prefix_case(job):
    case,group,programs=job
    from prism.v2.operators import execute
    ref,top,xtc=static_data(case)
    tasks={h:translate(programs[h],ref,top) for h in {r["task_sha256"] for _,r in group}}
    obs_by_origin=defaultdict(list)
    for i,r in group:obs_by_origin[r["origin"]].append((i,r))
    rows=[]
    with md.open(str(xtc)) as reader:
        for origin,bundle in obs_by_origin.items():
            obs,times=raw_window(reader,ref,origin-20,21)
            for i,r in bundle:
                t,a,support=tasks[r["task_sha256"]]
                x=execute(t.observable,obs)
                if not np.array_equal(x,execute(a.observable,obs)):raise ValueError("physical alias differs")
                sig=sha256(np.asarray(x,dtype="<f8").tobytes()).hexdigest()
                if sig!=r.get("native_prefix_sha256",sig):raise ValueError(f"registered native prefix changed: {r}")
                rows.append(dict(index=i,author_hash=t.hash,positional_hash=a.hash,operands_sha256=support,
                    physical_prefix_sha256=sig,start_ns=float(times[0]),end_ns=float(times[-1])))
    return rows


def case_jobs():
    cfg,q,groups=inputs()
    return [(c,groups[c["system"],c["replica"]],{r["task_sha256"]:q["programs"][r["task_sha256"]]
             for _,r in groups[c["system"],c["replica"]]}) for c in cfg["systems"]]


def audit_prefix(workers):
    started=perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=[r for batch in pool.map(audit_prefix_case,case_jobs()) for r in batch]
    packed_write(DEST/"prefix_audit.json.gz",dict(rows=sorted(rows,key=lambda r:r["index"]),elapsed_s=perf_counter()-started))


def prepare_case(job):
    from prism.v2.deployment import prepare_forecast
    from prism.v2.progressive_projector import ProgressiveProjector
    case,group,programs,mode=job
    stage="prepare" if mode=="calibrated" else "raw_prepare"
    path=data_file(case,stage,"pkl")
    state=json_file(POLICY)["policy"]
    if mode=="raw": state=dict(state,thresholds=[0.,0.])
    policy=ProgressiveProjector.from_state(state)
    ref,top,xtc=static_data(case)
    tasks={h:translate(programs[h],ref,top) for h in programs}
    obs_by_origin=defaultdict(list)
    for i,r in group:obs_by_origin[r["origin"]].append((i,r))
    tick=perf_counter()
    states={}
    selected=[]
    alias_probe=set()
    with md.open(str(xtc)) as reader:
        for origin,bundle in sorted(obs_by_origin.items()):
            obs,times=raw_window(reader,ref,origin-20,21)
            for i,r in bundle:
                family=r["family"]
                t,a,_=tasks[r["task_sha256"]]
                kwargs=dict(policy=policy,state_budget=CAPS[family])
                arms=[("own",{}),("target_only",dict(max_adds=0))]
                for j,d in bundle:
                    if j==i: continue
                    name=d["family"] if d["family"]!=family else "other_region"
                    arms.append(("from_"+name,dict(selection_task=tasks[d["task_sha256"]][0])))
                for arm,options in arms:
                    start=perf_counter()
                    p=prepare_forecast(t,ref,obs,times,**kwargs,**options)
                    elapsed=perf_counter()-start
                    sig=physical_signature(p)
                    if not np.array_equal(p.histories[0],p.histories[0][-p.retained_frames[0]:]):
                        raise ValueError("illegal retained target history")
                    states.setdefault((i,sig),p)
                    rec=dict(i=i,arm=arm,signature=sig,kinds=list(p.kinds),retained=list(p.retained_frames),
                        encoded=int(p.state_scalars),persistent=int(sum(p.retained_frames)),trace=p.trace,
                        mapping=p.mapping.hash,elapsed_s=elapsed)
                    selected.append(rec)
                    if arm=="own" and family not in alias_probe:
                        alt=prepare_forecast(a,ref,obs,times,**kwargs)
                        if physical_signature(alt)!=sig:raise ValueError("positional alias changed selection or histories")
                        if [x.get("action") for x in alt.trace]!=[x.get("action") for x in p.trace]:
                            raise ValueError("positional alias changed progressive actions")
                        alias_probe.add(family)
                        rec["alias_verified"]=True
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix(".tmp").open("wb") as f:pickle.dump(states,f)
    path.with_suffix(".tmp").replace(path)
    return dict(selected=selected,elapsed_s=perf_counter()-tick,system=case["system"],replica=case["replica"],
                scratch_sha256=digest(path))


def prepare(workers,mode="calibrated"):
    tick=perf_counter()
    jobs=case_jobs()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        reports=list(pool.map(prepare_case,((*j,mode) for j in jobs)))
    packed_write(DEST/("selection.json.gz" if mode=="calibrated" else "raw_selection.json.gz"),dict(cases=reports,elapsed_s=perf_counter()-tick,workers=workers,
        parents={str(k):digest(k) for k in (POLICY,DEST/"queries.json.gz",DEST/"prefix_audit.json.gz")},
        sources={str(k):digest(Path(k)) for k in ("prism/v2/deployment.py","prism/v2/progressive_projector.py")}))


def innovations(group,family,sample_seed,draws,k):
    from scripts import v2_evaluate_atlas_neural_memory as neural
    from scripts import v2_benchmark_atlas_context as trial
    target=neural.noise_for(family,group,sample_seed,draws)[...,:1]
    keys=trial.forecast_seed_keys(neural.identities(group))
    cols=[target]
    for j in range(1,k):
        cols.append(np.stack([np.random.default_rng(np.random.SeedSequence([sample_seed,q,20270111,j]))
                        .normal(size=(draws,50,1)) for q in keys]))
    return np.concatenate(cols,axis=-1)


def get_states(*, restore=False):
    states={}
    registry=defaultdict(dict)
    for mode,selection,stage in (("calibrated","selection.json.gz","prepare"),("raw","raw_selection.json.gz","raw_prepare")):
        reports=rows_file(DEST/selection)
        for report in reports["cases"]:
            path=data_file(report,stage,"pkl")
            if restore and (not path.exists() or digest(path)!=report["scratch_sha256"]):
                jobs={(c["system"],c["replica"]):(c,group,programs) for c,group,programs in case_jobs()}
                rebuilt=prepare_case((*jobs[report["system"],report["replica"]],mode))
                exact=lambda doc:{(r["i"], r["arm"]):(r["signature"],r["mapping"]) for r in doc["selected"]}
                if exact(rebuilt)!=exact(report):raise ValueError("regenerated selection differs from seal")
            elif not restore and not path.is_file():
                raise ValueError("run restore-cache to recover prepared inputs and generated path payloads")
            with path.open("rb") as f: batch=pickle.load(f)
            for item,p in batch.items():
                if physical_signature(p)!=item[1]:
                    raise ValueError("invalid serialized physical state")
            expected={(v["i"],v["signature"]) for v in report["selected"]}
            if set(batch)!=expected:raise ValueError("prepared mappings differ from sealed physical input registry")
            states.update(batch)
            for a in report["selected"]:
                name=a["arm"] if mode=="calibrated" or a["arm"]=="target_only" else "raw_"+a["arm"]
                if name in registry[a["i"]] and registry[a["i"]][name]["signature"]!=a["signature"]:
                    raise ValueError("fixed target-only cache differs between policies")
                registry[a["i"]][name]=a
    return states,registry


def predict_job(job):
    from prism.v2.deployment import generate_forecasts,readout_paths
    from prism.v2.relational_dynamics import load_model
    chunk,ids=job
    cfg,q,_=inputs() if _CONFIG is None else (_CONFIG,_QUERIES,None)
    group=[q["rows"][i] for i,_ in ids]
    family=group[0]["family"]
    prepared=[_STATES[k] for k in ids]
    duration={}
    reads=defaultdict(dict)
    draws=cfg["draws"][family]
    saved={}
    tic=perf_counter()
    noises=[innovations(group,family,ss,draws,len(prepared[0].kinds)) for ss in cfg["sample_seeds"][family]]
    noise_seconds=perf_counter()-tic
    for seed in TRAIN_SEEDS:
        m=load_model(MODELS/f"seed_{seed}.json")
        elapsed=0.
        for si,noise in enumerate(noises):
            tick=perf_counter()
            joint=generate_forecasts(m,prepared,innovations=noise)
            elapsed+=perf_counter()-tick
            if not np.isfinite(joint).all():raise ValueError("nonfinite generated physical paths")
            x=np.ascontiguousarray(joint[...,0])
            label=f"{seed}_{si}"
            if family=="T02":
                saved[label]=x
            for j,(i,sig) in enumerate(ids):
                result=dict(path_sha256=sha256(np.ascontiguousarray(joint[j]).tobytes()).hexdigest())
                if family!="T02":
                    out=readout_paths(prepared[j].task,x[j])
                    value=out["event_probability"] if family=="T04" else out["onset_cdf"]
                    result["forecast"]=np.asarray(value).tolist()
                reads[f"{i}:{sig}"][label]=result
        duration[seed]=elapsed
    path=CACHE/"forecast"/f"{chunk}.npz"
    path.parent.mkdir(parents=True,exist_ok=True)
    if saved:
        with path.open("wb") as f:np.savez(f,**saved)
    return dict(chunk=chunk,ids=[[i,sig] for i,sig in ids],coordinates=list(prepared[0].kinds),
        retained=list(prepared[0].retained_frames),draws=draws,family=family,seconds=duration,noise_seconds=noise_seconds,
        forecasts=reads,scratch_sha256=digest(path) if saved else None)


_CONFIG=None
_QUERIES=None
_STATES=None


def predict(workers):
    global _CONFIG,_QUERIES,_STATES
    _CONFIG,_QUERIES,_=inputs()
    _STATES,registry=get_states()
    grouped=defaultdict(list)
    for (i,sig),p in sorted(_STATES.items()):
        grouped[_QUERIES["rows"][i]["family"],p.kinds,p.retained_frames].append((i,sig))
    jobs=[]
    for _,ids in sorted(grouped.items()):
        for start in range(0,len(ids),24):
            jobs.append((len(jobs),ids[start:start+24]))
    tick=perf_counter()
    # Fork shares sealed precomputed states read-only; workers receive only integer IDs, fit files and standard-normal sequences.
    import multiprocessing
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("fork")) as pool:
        parts=list(pool.map(predict_job,jobs))
    archive=DEST/"forecasts.json.gz"
    packed_write(archive,dict(chunks=parts))
    paths=[DEST/y for y in ("config.json","raw_diagnostic_config.json","queries.json.gz","prefix_audit.json.gz",
                             "selection.json.gz","raw_selection.json.gz")]
    paths += [MODELS/f"seed_{s}.json" for s in TRAIN_SEEDS]+[POLICY,MODELS/"config.json",Path(__file__),
        Path("prism/v2/progressive_projector.py"),Path("prism/v2/deployment.py"),Path("prism/v2/relational_dynamics.py")]
    logical=sum(len(arm) for arm in registry.values())
    _write(DEST/"forecast_seal.json",dict(archive_sha256=digest(archive),source_hashes={str(p):digest(p) for p in paths},
        unique_physical_states=len(_STATES),logical_states=logical,logical_ensembles=logical*9,
        unique_ensembles=len(_STATES)*9,registered_rows=len(registry),training_seeds=TRAIN_SEEDS,
        elapsed_s=perf_counter()-tick,workers=workers,
        prediction_only=True,native_reference_read=False,
        sampling="Registered family-specific target stream, component 0 for the tangent torsion. Extra variable streams are independently salted by column. Identical physical target, input histories, static references and kind sequence for one row reuse a numerical rollout across arms. All arms have their own measured projection call."))


def reference_case(job):
    from prism.v2.labels import label_future
    from prism.v2.operators import execute
    case,group,programs=job
    ref,top,xtc=static_data(case)
    by_origin=defaultdict(list)
    for i,r in group:by_origin[r["origin"]].append((i,r))
    tasks={h:translate(programs[h],ref,top)[0] for h in programs}
    data=[]
    with md.open(str(xtc)) as reader:
        for origin,bundle in by_origin.items():
            obs,_=raw_window(reader,ref,origin-20,21)
            future,_=raw_window(reader,ref,origin+1,50)
            for i,r in bundle:
                t=tasks[r["task_sha256"]]
                x=execute(t.observable,obs)
                y=execute(t.observable,future)
                label=label_future(t,np.r_[x,y],20)
                event=label.event_frame-label.start if label.event else None
                data.append((i,x,y,event))
    return data


def as_metrics(p,family,future,event):
    if family=="T02":
        # Explicit chord distance and pair term, independent of the sorted circular energy implementation.
        loss=2*np.abs(np.sin((p-future)/2)).mean()
        spread=np.abs(np.sin((p[:,None]-p[None,:])/2)).mean()
        return float(loss-spread)
    if family=="T04":
        return float((p-float(event is not None))**2)
    targets=np.arange(1,50)>=(50 if event is None else event)
    return float(np.mean((np.asarray(p)-targets)**2))


def compare_group(rows,arm,other,eligible=None):
    by=defaultdict(lambda:defaultdict(list))
    for r in rows:
        if arm not in r["scores"] or other not in r["scores"] or (eligible and not eligible(r)):continue
        by[r["cluster"]][r["system"]].append([r["scores"][k] for k in (arm,other)])
    if not by:return dict(n=0,clusters=0)
    values=np.stack([np.mean([np.mean(proteins[s],axis=0) for s in sorted(proteins)],axis=0)
                     for _,proteins in sorted(by.items())])
    x=values[:,0]-values[:,1]
    rng=np.random.default_rng(20261202)
    ci=np.quantile(x[rng.integers(len(x),size=(5000,len(x)))].mean(axis=1),[.025,.975]).tolist() if len(x)>1 else None
    return dict(n=sum(len(v) for p in by.values() for v in p.values()),clusters=len(by),
        score=float(values[:,0].mean()),control=float(values[:,1].mean()),delta=float(x.mean()),ci95=ci)


def score(workers,output=None):
    output=DEST if output is None else Path(output)
    output.mkdir(parents=True,exist_ok=True)
    from scripts import v2_benchmark_atlas_controls as controls
    from prism.v2 import dynamics
    seal=json_file(DEST/"forecast_seal.json")
    if digest(DEST/"forecasts.json.gz")!=seal["archive_sha256"]:
        raise ValueError("prediction archive differs from seal")
    cfg,q,_=inputs()
    cases=case_jobs()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        truth={i:(x,y,event) for block in pool.map(reference_case,cases) for i,x,y,event in block}
    if len(truth)!=len(q["rows"]):raise ValueError("incomplete private reference scoring pass")
    prior={tuple(r["identity"]):r for r in rows_file(PRIOR/"combined.json.gz")["rows"]}
    targets={controls._window_key(r):r for r in rows_file(PRIOR/"targets.json.gz")["rows"]}
    _,registry=get_states()
    shards=rows_file(DEST/"forecasts.json.gz")["chunks"]
    scores=defaultdict(dict)
    for b in shards:
        if b["scratch_sha256"]:
            file=CACHE/"forecast"/f"{b['chunk']}.npz"
            if b["scratch_sha256"]!=digest(file):raise ValueError("physical path scores must use the frozen samples")
            with np.load(file,allow_pickle=False) as archive:
                paths={name:archive[name] for name in archive.files}
        for j,(i,sig) in enumerate(b["ids"]):
            row=q["rows"][i]
            f=row["family"]
            _,future,event=truth[i]
            all_seeds={}
            for k,v in b["forecasts"][f"{i}:{sig}"].items():
                value=paths[k][j] if f=="T02" else v["forecast"]
                all_seeds[k]=as_metrics(value,f,future,event)
            scores[i][sig]=all_seeds
    raw=[]
    physical_fit=json_file(BASE/"atlas_t02_physical_v2.fit.json")["models"]["phi"]
    var=dynamics.TokenDynamics(physical_fit["history"],*(np.asarray(physical_fit[k]) for k in ("mean","scale","coef","noise")),controls.RIDGE)
    from scripts import v2_evaluate_atlas_neural_memory as neural
    for i,r in enumerate(q["rows"]):
        hist,future,event=truth[i]
        k=controls._window_key(r)
        if k in targets:
            if not np.array_equal(future,targets[k]["future"]) or event!=targets[k]["event_lead"]:
                raise ValueError("registered native future or event differs")
            baseline={name:float(v) for name,v in prior[k]["scores"].items() if not any(name.endswith(str(seed)) for seed in TRAIN_SEEDS)}
        else:
            if r["track"]!="extra_unseen_region":raise ValueError("missing registered same-window comparator")
            persistence=as_metrics(np.full((1,50),hist[-1]),"T02",future,None)
            seeded=[]
            for ss in cfg["sample_seeds"]["T02"]:
                z=neural.noise_for("T02",[r],ss,32)
                p=controls.decode("T02",dynamics.generate_batch(var,controls.encode("T02",hist[None]),z))[0]
                seeded.append(as_metrics(p,"T02",future,None))
            baseline={"persistence":persistence,"var21":float(np.mean(seeded))}
        seeded={a:scores[i][v["signature"]] for a,v in registry[i].items()}
        arms={a:dict(encoded=v["encoded"],persistent=v["persistent"],retained=v["retained"],kinds=v["kinds"],
            signature=v["signature"]) for a,v in registry[i].items()}
        raw.append(dict(index=i,**{k:r[k] for k in ("system","replica","cluster","origin","track","family","query","kind")},
            event_lead=event,arms=arms,seeded=seeded,scores=baseline|{a:float(np.mean(list(v.values()))) for a,v in seeded.items()}))
    packed_write(output/"scored.json.gz",dict(rows=raw,forecasts_sha256=seal["archive_sha256"]))
    summarize(raw,seal,output)


def replay_one(job):
    from prism.v2.deployment import prepare_forecast,generate_forecasts
    from prism.v2.progressive_projector import ProgressiveProjector
    from prism.v2.relational_dynamics import load_model
    from scripts.v2_forecast import read_observed_xtc
    c,r,i,program,sig,records,mode=job
    ref,top,xtc=static_data(c)
    t,a,_=translate(program,ref,top)
    with md.open(str(xtc)) as reader:
        obs,times=raw_window(reader,ref,r["origin"]-20,21)
    state=json_file(POLICY)["policy"]
    if mode=="raw":state=dict(state,thresholds=[0.,0.])
    policy=ProgressiveProjector.from_state(state)
    f=r["family"]
    cfg=json_file(DEST/"config.json")
    model=load_model(MODELS/f"seed_{TRAIN_SEEDS[0]}.json")
    p=prepare_forecast(a,ref,obs,times,policy=policy,state_budget=CAPS[f])
    if physical_signature(p)!=sig:raise ValueError("alias changed archived physical signature")
    checks=0
    for seed in TRAIN_SEEDS:
        m=load_model(MODELS/f"seed_{seed}.json")
        for si,ss in enumerate(cfg["sample_seeds"][f]):
            z=innovations([r],f,ss,cfg["draws"][f],len(p.kinds))
            joint=generate_forecasts(m,[p],innovations=z)[0]
            if sha256(np.ascontiguousarray(joint).tobytes()).hexdigest()!=records[f"{seed}_{si}"]["path_sha256"]:
                raise ValueError("standalone native prefix/positional DSL replay differs from pre-reference physical ensemble")
            checks+=1
    with tempfile.TemporaryDirectory() as directory:
        directory=Path(directory)
        # Conversion is a round trip on the registered XTC grid. Both public entries see the exact same re-read coordinates.
        trajectory=md.Trajectory(obs.xyz_nm.astype("f4"),top,time=times*1000.)
        file=directory/"prefix.xtc"
        trajectory.save_xtc(str(file))
        recovered,clock=read_observed_xtc(ref,file,21)
        p=prepare_forecast(t,ref,recovered,clock,policy=policy,state_budget=CAPS[f])
        direct=generate_forecasts(model,[p],seed=4721,draws=8)[0]
        taskfile=directory/"task.json"
        taskfile.write_text(json.dumps(t.raw))
        policyfile=directory/"policy.json"
        policyfile.write_text(json.dumps(dict(policy=state)))
        out=directory/"pred.npz"
        args=["python","-m","scripts.v2_forecast","--pdb",str(source_root()/c["pdb"]),"--prefix",str(file),
              "--task",str(taskfile),"--policy",str(policyfile),"--model",str(MODELS/f"seed_{TRAIN_SEEDS[0]}.json"),
              "--state-budget",str(CAPS[f]),"--seed","4721","--draws","8","--out",str(out)]
        subprocess.run(args,check=True,capture_output=True)
        with np.load(out,allow_pickle=False) as archive:
            delta=float(np.max(np.abs(archive["paths"]-direct)))
            if delta>1e-12 or not np.allclose(archive["time_ns"],times[-1]+.1*np.arange(1,51),atol=1e-10,rtol=0):
                raise ValueError("native CLI differs from in-process replay or changed forecast time")
        extra=np.concatenate([obs.xyz_nm,obs.xyz_nm[-1:]+.13],axis=0)
        md.Trajectory(extra.astype("f4"),top,time=np.r_[times,times[-1]+.1]*1000.).save_xtc(str(directory/"overlong.xtc"))
        try: read_observed_xtc(ref,directory/"overlong.xtc",21)
        except ValueError as e:
            if "exactly" not in str(e):raise
        else:raise ValueError("prefix feeder accepted a post-decision coordinate")
    return dict(i=i,mode=mode,track=r["track"],family=f,system=r["system"],kinds=list(p.kinds),
        archived_full_path_hashes=checks,alias_unchanged=True,cli_max_path_error=delta,overlong_rejected=True,
        reencoding_coordinate_max_nm=float(np.max(np.abs(recovered.xyz_nm-obs.xyz_nm))))


def replay(workers):
    cfg,q,_=inputs()
    if digest(DEST/"forecasts.json.gz")!=json_file(DEST/"forecast_seal.json")["archive_sha256"]:
        raise ValueError("replay requires immutable forecasts")
    forecast=rows_file(DEST/"forecasts.json.gz")["chunks"]
    pred={k:v for b in forecast for k,v in b["forecasts"].items()}
    _,reg=get_states()
    cases={(c["system"],c["replica"]):c for c in cfg["systems"]}
    selected={}
    for i,r in enumerate(q["rows"]):
        for mode,arm in (("calibrated","own"),("raw","raw_own")):
            k=r["track"],r["family"],mode
            selection=reg[i][arm]
            # Geometry / trace only. For raw probes prefer a true spatial selection, retaining each declared role/family.
            rank=(-len(selection["kinds"]),key(r))
            if k not in selected or rank<selected[k][0]:
                sig=selection["signature"]
                selected[k]=(rank,(cases[r["system"],r["replica"]],r,i,q["programs"][r["task_sha256"]],sig,pred[f"{i}:{sig}"],mode))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        checks=list(pool.map(replay_one,[v[1] for v in selected.values()]))
    _write(DEST/"replay.json",dict(checks=checks,total_ensembles=sum(r["archived_full_path_hashes"] for r in checks),
        sources=dict(forecast_seal=digest(DEST/"forecast_seal.json"),package=digest(Path("prism/v2/deployment.py")),
          cli=digest(Path("scripts/v2_forecast.py"))),failures=[]))


def summarize(rows,seal,output):
    groups=defaultdict(list)
    for r in rows:groups[r["track"],r["family"]].append(r)
    results={}
    for (track,f),sub in sorted(groups.items()):
        arms=list(sub[0]["arms"])
        controls=sorted(set.intersection(*(set(r["scores"]) for r in sub))-set(arms))
        info={}
        for own in ("own","raw_own"):
            others=[v for v in arms if v=="target_only" or v.startswith("from_" if own=="own" else "raw_from_")]
            comparisons={}
            for b in others+controls:
                pair={"all":compare_group(sub,own,b)}
                if b in arms:
                    for label,fields in (("equal_encoded",("encoded",)),("equal_actual",("persistent",)),("equal_H",("retained",)),
                                        ("equal_all_different_mapping",("encoded","persistent","retained"))):
                        def predicate(r,flags=fields,different=label.endswith("different_mapping")):
                            m,n=r["arms"][own],r["arms"][b]
                            return all(m[k]==n[k] for k in flags) and (not different or m["signature"]!=n["signature"])
                        pair[label]=compare_group(sub,own,b,predicate)
                    pair["same_physical_state"]=sum(r["arms"][own]["signature"]==r["arms"][b]["signature"] for r in sub)
                comparisons[b]=pair
            info[own]=dict(comparisons=comparisons,actions=dict(Counter(str(len(r["arms"][own]["retained"])-1) for r in sub)))
        counts=Counter()
        for r in sub:
            for a,v in r["arms"].items():
                counts[a,tuple(v["kinds"]),tuple(v["retained"]),v["encoded"],v["persistent"]]+=1
        costs=[dict(arm=a,kinds=k,retained=h,encoded=d,persistent=actual,n=n) for (a,k,h,d,actual),n in sorted(counts.items())]
        results[f"{track}/{f}"]=dict(rows=len(sub),clusters=len({r["cluster"] for r in sub}),events=sum(r["event_lead"] is not None for r in sub),
            policies=info,costs=costs)
    select={}
    for mode,name in (("calibrated","selection"),("raw","raw_selection")):
        data=rows_file(DEST/f"{name}.json.gz")
        per=defaultdict(float)
        for c in data["cases"]:
            for r in c["selected"]:per[r["arm"]]+=r["elapsed_s"]
        select[mode]=dict(wall_s=data["elapsed_s"],worker_projection_s=dict(per))
    f=rows_file(DEST/"forecasts.json.gz")["chunks"]
    byshape=defaultdict(lambda:[0.,0])
    for b in f:
        key=(tuple(b["coordinates"]),tuple(b["retained"]))
        byshape[key][0]+=sum(b["seconds"].values()); byshape[key][1]+=len(b["ids"])*b["draws"]*9
    t=[dict(kinds=k,retained=h,generate_worker_s=v[0],physical_paths=v[1]) for (k,h),v in sorted(byshape.items())]
    _write(output/"summary.json",dict(roles=results,projection_cost=select,generation_by_shape=t,seal=seal,
          score_sha256=digest(output/"scored.json.gz"),native_replay_sha256=digest(DEST/"replay.json"),
          recorded_failures=[],historical_baselines="Prior exact same-window archives. Their individual histories, seeds and timings are recorded in the cited original configurations. VAR21 and four-family neural baselines consume the entire 21-frame target, not the projected H=2..4."))


def restore_cache(workers):
    """Rebuild local numerical caches from sealed origins/checkpoints without reference futures."""
    global _CONFIG,_QUERIES,_STATES
    _CONFIG,_QUERIES,_=inputs()
    jobs={(c["system"],c["replica"]):(c,g,p) for c,g,p in case_jobs()}
    missing=[]
    for mode,name,stage in (("calibrated","selection","prepare"),("raw","raw_selection","raw_prepare")):
        for item in rows_file(DEST/f"{name}.json.gz")["cases"]:
            cache=data_file(item,stage,"pkl")
            if not cache.is_file():
                missing.append(((*jobs[item["system"],item["replica"]],mode),item))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for (_,previous),rebuilt in zip(missing,pool.map(prepare_case,(job for job,_ in missing)),strict=True):
            fields=lambda item:{(r["i"],r["arm"]):(r["mapping"],r["signature"]) for r in item["selected"]}
            if fields(previous)!=fields(rebuilt):raise ValueError("fresh native physical preparation changed")
    _STATES,_=get_states()
    frozen=rows_file(DEST/"forecasts.json.gz")["chunks"]
    missing=[b for b in frozen if b["scratch_sha256"] and
             (not (CACHE/"forecast"/f"{b['chunk']}.npz").is_file() or
              digest(CACHE/"forecast"/f"{b['chunk']}.npz")!=b["scratch_sha256"])]
    import multiprocessing
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("fork")) as pool:
        for old,new in zip(missing,pool.map(predict_job,((b["chunk"],[tuple(v) for v in b["ids"]]) for b in missing)),strict=True):
            if new["scratch_sha256"]!=old["scratch_sha256"] or new["forecasts"]!=old["forecasts"]:
                raise ValueError("regenerated path payload differs from sealed pre-reference predictions")


def audit():
    from scripts import v2_benchmark_atlas_controls as controls
    from scripts import v2_benchmark_atlas_context as trial
    from prism.v2.labels import label_future
    cfg,q,groups=inputs()
    rows=rows_file(DEST/"scored.json.gz")["rows"]
    old_file=BASE/"atlas_joint_retention_v1/raw.json.gz"
    duplicate=BASE/"atlas_second_add_v1/raw.json.gz"
    old={controls._window_key(r):r for r in rows_file(old_file)["rows"]}
    other={controls._window_key(r):r for r in rows_file(duplicate)}
    by=defaultdict(list)
    old_timing=defaultdict(lambda:np.zeros(3))
    for r in rows:
        if r["track"]=="extra_unseen_region":continue
        k=controls._window_key(r)
        ref=old[k]
        seed_score=ref["action_scores"]["target_long"]
        m=ref["state_costs"]["target_long"]
        loss=float(np.mean(seed_score))
        if (loss!=ref["scores"]["target_long"] or abs(loss-other[k]["scored"]["target_long"])>1e-12 or
            r["arms"]["own"]["retained"]!=[m["H"]] or r["arms"]["own"]["encoded"]!=m["persistent_scalars"]):
            raise ValueError("historical fixed budget, seeds or independent frozen scores differ")
        r["scores"]["fixed_VAR_H"]=loss
        by[r["track"]+"/"+r["family"]].append(r)
        old_timing[r["family"]]+=np.asarray([m["projection_seconds_per_origin"],m["generate_decode_seconds_per_origin"],1])
    if len(old)!=2886 or sum(map(len,by.values()))!=2886:raise ValueError("changed fixed VAR denominator")
    fixed={k:compare_group(group,"own","fixed_VAR_H") for k,group in sorted(by.items())}
    root_cases=json_file(MODELS/"training_sources.json")["cases"]
    tc={v["cluster"] for v in root_cases}
    atlas_train={v["system"] for v in root_cases}
    new={c["system"] for c in cfg["systems"] if c["track"]=="extra_unseen_region"}
    if len(atlas_train)!=30 or len(new)!=1:raise ValueError("changed source membership")
    bytrack=defaultdict(list)
    for c in cfg["systems"]:bytrack[c["track"]].append(c)
    roles={k:dict(sources=len(g),overlap_r1_systems=len(atlas_train&{x["system"] for x in g}),
                   overlap_r1_clusters=len(tc&{x["cluster"] for x in g}),replicas=sorted({x["replica"] for x in g})) for k,g in bytrack.items()}
    # Directly re-evaluate all primary scores on one deterministic probe from each task / track against the registered score routine.
    probes={}
    for i,r in enumerate(q["rows"]):probes.setdefault((r["track"],r["family"]),i)
    states,reg=get_states()
    jobs=case_jobs()
    jobs=[(c,[(i,r) for i,r in g if i in probes.values()],pr) for c,g,pr in jobs if any(i in probes.values() for i,_ in g)]
    truths={i:(x,y,e) for job in jobs for i,x,y,e in reference_case(job)}
    max_error=0.;count=0
    from prism.v2.deployment import generate_forecasts
    from prism.v2.relational_dynamics import load_model
    for i in probes.values():
        r=q["rows"][i];f=r["family"]
        x,y,e=truths[i]
        for arm in ("own","raw_own"):
            sig=reg[i][arm]["signature"]
            p=states[i,sig]
            truth=label_future(p.task,np.r_[x,y],20)
            for seed in TRAIN_SEEDS:
                model=load_model(MODELS/f"seed_{seed}.json")
                for si,ss in enumerate(cfg["sample_seeds"][f]):
                    z=innovations([r],f,ss,cfg["draws"][f],len(p.kinds))
                    sample=generate_forecasts(model,[p],innovations=z)[...,0]
                    actual=trial.score_ensembles(p.task,f,sample[:,None],[truth])[0,0]
                    max_error=max(max_error,abs(float(actual)-rows[i]["seeded"][arm][f"{seed}_{si}"]))
                    count+=1
    if max_error>1e-12:raise ValueError("separately implemented circular/event loss differs")
    _write(DEST/"audit.json",dict(fixed_budget_matched_VAR=fixed,primary_independent_scores=count,max_score_error=max_error,
         fixed_VAR_projection_generate_s_per_origin={f:(v[:2]/v[2]).tolist() for f,v in old_timing.items()},
         fixed_VAR_training_sources=30,source_overlap=roles,primary_rows=len(rows),primary_native_future_exact=2886,
         target_long_duplicated_studies_matched=2886,scored_sha256=digest(DEST/"scored.json.gz"),
         fixed_VAR_sources={str(v):digest(v) for v in (old_file,duplicate)}))


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=["freeze","prefix","prepare","prepare_raw","forecast","replay","score","audit","restore-cache"])
    ap.add_argument("--workers",type=int,default=12)
    ap.add_argument("--output",type=Path,help="separate writable location for native score outputs")
    args=ap.parse_args()
    if args.stage=="freeze":register()
    elif args.stage=="prefix":audit_prefix(args.workers)
    elif args.stage.startswith("prepare"):prepare(args.workers,"raw" if args.stage=="prepare_raw" else "calibrated")
    elif args.stage=="forecast":predict(args.workers)
    elif args.stage=="replay":replay(args.workers)
    elif args.stage=="audit":audit()
    elif args.stage=="restore-cache":restore_cache(args.workers)
    else:score(args.workers,args.output)
