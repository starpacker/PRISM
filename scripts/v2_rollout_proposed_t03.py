"""Train and independently roll out registered ATLAS rotamer tasks from proposed physical coordinates."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import traceback

import mdtraj as md
import numpy as np
from scipy.linalg import solve

from prism.v2 import atlas
from prism.v2.benchmark_scores import circular_passage_cdf
from prism.v2.labels import circular_initial_core
from prism.v2.operators import execute, gyration
from prism.v2.proposed_t03_rollout import bridge_features, forecast_angles
from prism.v2.proposer_critic import ComponentProposer, composite
from prism.v2.relational_dynamics import KINDS, PARAMETERS, chart, load_model, local_features, set_features, wrap
from prism.v2.sidechain_proposer import SidechainRegionProposer, expanded_bank, feature_rows
from prism.v2.taskspec import parse_task
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_evaluate_deployed_prism as deploy
from scripts import v2_train_proposer_critic as critic
from scripts import v2_train_region_proposer as base
from scripts import v2_train_relational_dynamics as dynamics
from scripts import v2_train_sidechain_proposer as side
from scripts.v2_benchmark_atlas_second_add import read_gzip
from scripts.v2_train_open_relational_projector import writez

DEST=side.DEST.with_name("atlas_proposed_t03_rollout_v1")
REFERENCE=side.DEST.with_name("atlas_t03_rotamer_v1")
ARMS=("direct_chi1","ridge_proposer","component_proposer","component_indirect","component_swapped")
FITTED_ARMS=ARMS[1:]


def freeze():
    prior,old, cfg=critic.registered()
    rotamer=base.read(REFERENCE/"config.json")
    observed={(r["track"],r["system"],r["replica"]) for r in prior["development"]}
    canonical={(r["track"],r["system"],r["replica"]) for r in rotamer["cases"] if r["track"]!="train"}
    if observed!=canonical or len(canonical)!=111:
        raise ValueError("development differs from the registered T03 experiment")
    fit=base.read(critic.DEST/"fit.json")
    if fit["config_sha256"]!=cfg["sha256"]:
        raise ValueError("component critic not established")
    sources=[Path(__file__),Path("prism/v2/proposed_t03_rollout.py"),critic.DEST/"fit.json",
             side.DEST/"fit.json",REFERENCE/"config.json",Path(dynamics.__file__),
             Path("prism/v2/relational_dynamics.py"),Path("prism/v2/benchmark_scores.py")]
    coverage._write(DEST/"config.json",dict(
        commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        snapshot={str(p):base.file_hash(p) for p in sources},critic_config_sha256=cfg["sha256"],
        reference_sha256=base.file_hash(REFERENCE/"raw.json.gz"),
        train_clusters=prior["levels"]["120"],development_trajectories=len(canonical),arms=ARMS,
        seeds=rotamer["seeds"],draws=32,history_frames=3,observed_frames=21,stride_ns=.1,horizon_frames=50,
        training="Fit shared angle/distance/contact dynamics and per-type instantaneous circular bridge "
                 "using all 120 R1. Learned maps come from the first 2 ns of each R1 trajectory. "
                 "Per-type coordinate controls and Rg keep the typed dynamics estimator identified.",
        inference="New window independently selects a singleton from only its available raw 21 frames. "
                  "Advance only its final 3 samples. Indirect readout uses only generated scalar, static "
                  "geometry, and a single R1 empirical residual per path. True initial core defines eligibility and scoring.",
        scoring="Seal stochastic CDFs before opening archived reference evaluation. Use original onset Brier "
                "over 49 identifiable lead times. Compare matched direct chi1, wrong-region, persistence, "
                "and archived VAR21, duration-aware Markov and direct HGB. Different history and estimator contracts annotated."))


def registered():
    prior,_, c=critic.registered()
    cfg=base.read(DEST/"config.json")
    if cfg["critic_config_sha256"]!=c["sha256"] or any(
            base.file_hash(Path(p))!=h for p,h in cfg["snapshot"].items()):
        raise ValueError("frozen rollout sources were changed")
    return prior, dict(cfg,sha256=base.file_hash(DEST/"config.json"))


def policies():
    mlp=base.read(critic.DEST/"fit.json")["models"]["ranked"]
    ridge=base.read(side.DEST/"fit.json")["models"]["expanded_matched"]
    return [ComponentProposer.from_state(p) for p in mlp],SidechainRegionProposer.from_state(ridge).ranker


def routes(tasks,ref,prefix,candidates,scalar,models,ridge):
    costs=[]
    old=[]
    exact=[]
    for task in tasks:
        features=feature_rows(task,ref,prefix,candidates,values=scalar)
        a=np.mean([composite(m.estimates(features,True)) for m in models],axis=0)
        costs.append(a)
        old.append(int(ridge.predict(features).argmax()))
        exact.append(features[:,-1]>.5)
    chosen=[int(a.argmin()) for a in costs]
    for i,task in enumerate(tasks):
        other=(i+1)%len(tasks)
        out=dict(direct_chi1=(task.observable,"direct_chi1",True))
        inds=int(np.where(exact[i],np.inf,costs[i]).argmin())
        for arm,j in zip(FITTED_ARMS,(old[i],chosen[i],inds,chosen[other]),strict=True):
            c=candidates[j]
            out[arm]=(c.node,c.name,bool(exact[i][j]))
        yield out


def transition_table(kind,series,reference,origins):
    x=chart(kind,series)
    z=x[origins[:,None]-2+np.arange(3)]
    next_state=x[origins+1]-x[origins]
    if kind=="torsion":
        next_state=wrap(next_state)
    own=local_features(kind,z,chart(kind,reference))
    return set_features((kind,),(own,))[0],np.full(len(origins),KINDS.index(kind)),next_state


_MODELS=None
_RIDGE=None


def install():
    global _MODELS,_RIDGE
    _MODELS,_RIDGE=policies()


def train_source(case):
    started=perf_counter()
    root=deploy.source_root()
    rep,stride=base.kernel.geometry(root,case)
    observed=atlas.build_structure(rep,np.arange(0,rep.n_frames,stride))
    ref=replace(observed,xyz_nm=md.load_pdb(str(root/case["pdb"])).xyz.astype(float))
    prefix=replace(observed,xyz_nm=observed.xyz_nm[:21])
    candidates=expanded_bank(ref,limit=_MODELS[0].anchor_limit)
    vals=np.stack([execute(c.node,prefix) for c in candidates])
    tasks=[task for family,task in base.task_list(root,case,np.count_nonzero(ref.atom_name=="CA"),
                                                 base.protocols()) if family=="T03"]
    if len(tasks)!=2:
        raise ValueError("expected two original rotamer sites on each registered protein")
    used={}
    bridge=[]
    programs=[]
    origins=np.arange(20,observed.n_frames-1,7)
    sample=np.arange(21,observed.n_frames,5)

    def measure(node):
        if node not in used:
            used[node]=(execute(node,observed),float(execute(node,ref)[0]))
        return used[node]

    for task, mapping in zip(tasks,routes(tasks,ref,prefix,candidates,vals,_MODELS,_RIDGE),strict=True):
        true,target_reference=measure(task.observable)
        # One deterministic control of each supported operator, independent of any future.
        items=list(mapping.values())
        types={c.node.op:c for c in candidates}
        items.extend((c.node,c.name,False) for c in types.values())
        unique={node:(name,direct) for node,name,direct in reversed(items)}
        for node,(name,direct) in unique.items():
            latent,reference=measure(node)
            programs.append(dict(task=task.hash,operator=node.op,program=name,direct=direct,
                                 trace_sha256=sha256(latent.tobytes()).hexdigest()))
            if not direct:
                delta=wrap(true[sample]-target_reference)
                bridge.append((node.op,bridge_features(node.op,latent[sample],reference,target_reference),
                               np.column_stack((np.sin(delta),np.cos(delta))),delta))
    measure(gyration())
    transitions=[transition_table(node.op,y,ref_value,origins) for node,(y,ref_value) in used.items()]
    table=tuple(np.concatenate(cols) for cols in zip(*transitions,strict=True))
    return case["cluster"],table,bridge,programs,perf_counter()-started


def train(workers):
    prior,cfg=registered()
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=workers,initializer=install) as pool:
        data=list(pool.map(train_source,prior["train"]))
    all_x,kinds,delta=tuple(np.concatenate([item[1][j] for item in data]) for j in range(3))
    weights=np.concatenate([np.full(len(t[1][0]),1/len(t[1][0])) for t in data])
    model,quality=dynamics.fit_parameters(all_x,kinds,delta,weights)
    kernels=dict(schema=dynamics.SCHEMA,stride_ns=model.stride_ns,kinds=KINDS,
                 parameters={k:getattr(model,k).tolist() for k in PARAMETERS},diagnostics=quality)
    coverage._write(DEST/"dynamics.json",kernels)
    by_kind=defaultdict(list)
    for cluster,_,rows,_,_ in data:
        for kind,x,y,d in rows:
            by_kind[kind].append((cluster,x,y,d))
    bridge={}
    for kind,values in by_kind.items():
        x,y,d=tuple(np.concatenate([v[j] for v in values]) for j in (1,2,3))
        n=Counter(v[0] for v in values)
        w=np.concatenate([np.full(len(row[1]),1/(n[row[0]]*len(row[1]))) for row in values])
        w/=w.sum()
        weighted=w[:,None]*x
        coef=solve(x.T@weighted+.02*np.eye(x.shape[-1]),weighted.T@y,assume_a="pos")
        pred=x@coef
        error=np.sort(wrap(d-np.arctan2(pred[:,0],pred[:,1])))
        residual=error[np.linspace(0,len(error)-1,min(512,len(error))).astype(int)]
        bridge[kind]=dict(coef=coef.tolist(),residual=residual.tolist(),rows=len(x),clusters=len(n))
    coverage._write(DEST/"fit.json",dict(config_sha256=cfg["sha256"],
        dynamics_sha256=base.file_hash(DEST/"dynamics.json"),readouts=bridge,dynamics=quality,
        train_clusters=len(data),workers_seconds=sum(x[-1] for x in data),elapsed_s=perf_counter()-start,
        schedules=dict(transition=[20,7],readout=[21,5]),programs=[dict(cluster=r[0],maps=r[3]) for r in data]))
    print(quality,flush=True)


def seeded_uniforms(case,task,origin,seed,shape):
    key=f"{case['system']}:{case['replica']}:{task.id}:{origin}:{seed}".encode()
    rng=np.random.default_rng(int.from_bytes(sha256(key).digest()[:8],"big"))
    return rng.normal(size=(1,*shape,1)),rng.random(shape[0])


_DYNAMICS=None
_BRIDGES=None


def install_forecast():
    global _DYNAMICS,_BRIDGES
    install()
    _DYNAMICS=load_model(DEST/"dynamics.json")
    _BRIDGES=base.read(DEST/"fit.json")["readouts"]


def forecast_case(args):
    case,sites,cfg=args
    root=deploy.source_root()
    started=perf_counter()
    rep,stride=base.kernel.geometry(root,case)
    targets=[parse_task(base.rotamer_dsl(q)) for q in sites]
    origins=list(coverage.window_origins((rep.n_frames-1)//stride+1,21,50))
    indices=np.unique(np.concatenate([np.arange(o-20,o+1) for o in origins]))
    # Supply only the union of explicitly permitted history frames to the native reader.
    permitted=atlas.build_structure(rep,indices*stride)
    ref=replace(permitted,xyz_nm=md.load_pdb(str(root/case["pdb"])).xyz.astype(float))
    candidates=expanded_bank(ref,limit=_MODELS[0].anchor_limit)
    cache={c.node:(execute(c.node,permitted),c.reference_value) for c in candidates}
    for q in targets:
        if q.observable not in cache:
            cache[q.observable]=(execute(q.observable,permitted),float(execute(q.observable,ref)[0]))
    records=[]
    for o in origins:
        take=np.searchsorted(indices,np.arange(o-20,o+1))
        prefix=replace(permitted,xyz_nm=permitted.xyz_nm[take])
        scalar=np.stack([cache[c.node][0][take] for c in candidates])
        for task,selection in zip(targets,routes(targets,ref,prefix,candidates,scalar,_MODELS,_RIDGE),strict=True):
            angular,target_reference=cache[task.observable]
            start=circular_initial_core(task,angular[take])
            if start is None:
                continue
            forecasts={}
            for arm,(node,name,direct) in selection.items():
                trace,reference=cache[node]
                retention=trace[take[-3:]]
                bridge=None if direct else _BRIDGES[node.op]
                cdf,digests=[],[]
                for seed in cfg["seeds"]:
                    normal,uniform=seeded_uniforms(case,task,o,seed,(cfg["draws"],cfg["horizon_frames"]))
                    offsets=None if direct else np.floor(uniform*len(bridge["residual"])).astype(int)
                    angles=forecast_angles(_DYNAMICS,node.op,retention,reference,target_reference,normal,
                                           direct=direct,bridge=bridge,offsets=offsets)
                    cdf.append(circular_passage_cdf(task,angular[take],angles).tolist())
                    digests.append(sha256(angles.tobytes()).hexdigest())
                forecasts[arm]=dict(operator=node.op,program=name,direct=direct,cdf=cdf,draw_sha256=digests,
                                    retained=retention.tolist(),retained_bytes=24,
                                    program_sha256=sha256(repr(node).encode()).hexdigest())
            records.append(dict(**{k:case[k] for k in ("system","cluster","track","replica")},
                origin=o,query=task.id,initial_basin=start, arms=forecasts))
    if coverage._tag(rep.path)!=case["xtc_stat"]:
        raise ValueError("registered source changed during prefix rollout")
    return records,perf_counter()-started


def forecast(workers):
    prior,cfg=registered()
    checkpoint=base.read(DEST/"fit.json")
    if checkpoint["dynamics_sha256"]!=base.file_hash(DEST/"dynamics.json") or checkpoint["config_sha256"]!=cfg["sha256"]:
        raise ValueError("wrong rollout checkpoint")
    t03=base.read(REFERENCE/"config.json")
    lookup={(r["system"],r["replica"]):r["queries"] for r in t03["cases"]}
    arguments=[(c,lookup[c["system"],c["replica"]],cfg) for c in prior["development"]]
    then=perf_counter()
    with ProcessPoolExecutor(max_workers=workers,initializer=install_forecast) as pool:
        saved=list(pool.map(forecast_case,arguments))
    out=DEST/"forecasts.json.gz"
    if out.exists():
        raise FileExistsError(out)
    records=[r for entries,_ in saved for r in entries]
    if len(records)!=2961:
        raise ValueError(f"changed native T03 denominators: {len(records)}")
    writez(out,dict(rows=records,fit_sha256=base.file_hash(DEST/"fit.json"),
                    workers_seconds=sum(t for _,t in saved),elapsed_s=perf_counter()-then))
    print("sealed",len(records),base.file_hash(out),flush=True)


def key(row):
    return row["system"],row["replica"],row["origin"],row["query"]


def evaluate():
    _,cfg=registered()
    forecasts=read_gzip(DEST/"forecasts.json.gz")
    if forecasts["fit_sha256"]!=base.file_hash(DEST/"fit.json") or cfg["reference_sha256"]!=base.file_hash(REFERENCE/"raw.json.gz"):
        raise ValueError("scores require the sealed forecast and unchanged independent labels")
    truth={key(r):r for r in read_gzip(REFERENCE/"raw.json.gz")["rows"]}
    if {key(r) for r in forecasts["rows"]}!=set(truth):
        raise ValueError("native eligible windows do not match independent T03 labels")
    hist=("persistence","var21","angular_duration","direct_hgb")
    rows=[]
    for r in forecasts["rows"]:
        target=truth[key(r)]
        if r["initial_basin"]!=target["initial_basin"]:
            raise ValueError("initial basin differs from archived raw geometry")
        onset=target["event_lead"]
        label=(np.arange(1,50)>=(onset if onset is not None else 50))
        score={arm:float(np.mean((np.asarray(info["cdf"])-label)**2)) for arm,info in r["arms"].items()}
        score.update({arm:target["scores"][arm]["onset_brier"] for arm in hist})
        rows.append(dict(**{k:r[k] for k in ("system","cluster","track","replica","origin","query")},
            hit=onset is not None,score=score,exact={arm:info["direct"] for arm,info in r["arms"].items()}))
    tracks={}
    for track in sorted({r["track"] for r in rows}):
        eligible=[r for r in rows if r["track"]==track]
        by_cluster=defaultdict(list)
        for r in eligible:
            by_cluster[r["cluster"]].append(r)
        bootstrap=np.random.default_rng(20261128).integers(len(by_cluster),size=(5000,len(by_cluster)))
        means={arm:np.array([np.mean([r["score"][arm] for r in group]) for group in by_cluster.values()])
               for arm in (*ARMS,*hist)}
        contrasts={}
        for arm in (*ARMS,*hist):
            delta=means["component_proposer"]-means[arm]
            contrasts[arm]=dict(mean=float(delta.mean()),ci95=np.quantile(delta[bootstrap].mean(axis=1),[.025,.975]).tolist())
        tracks[track]=dict(windows=len(eligible),clusters=len(by_cluster),hits=sum(r["hit"] for r in eligible),
            means={arm:float(values.mean()) for arm,values in means.items()},delta_vs_component=contrasts,
            direct_quartet={arm:sum(r["exact"][arm] for r in eligible) for arm in ARMS})
    path=DEST/"scores.json.gz"
    if path.exists():
        raise FileExistsError(path)
    writez(path,rows)
    coverage._write(DEST/"summary.json",dict(config_sha256=cfg["sha256"],track=tracks,scored_windows=len(rows),
        forecast_sha256=base.file_hash(DEST/"forecasts.json.gz"),scores_sha256=base.file_hash(path)))
    print(tracks,flush=True)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","train","forecast","evaluate"))
    parser.add_argument("--workers",type=int,default=12)
    args=parser.parse_args()
    try:
        if args.stage in ("train","forecast"):
            {"train":train,"forecast":forecast}[args.stage](args.workers)
        else:
            {"freeze":freeze,"evaluate":evaluate}[args.stage]()
    except Exception:
        log=DEST/(args.stage+".failure.json")
        if not log.exists():
            coverage._write(log,dict(traceback=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
