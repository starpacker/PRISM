"""Evaluate registered R1 open projector and one-step/multistep kernels on a locked native cohort."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import multiprocessing
import os
import pickle
import numpy as np
from scripts import v2_evaluate_deployed_prism as ev

BASE=ev.BASE
DEST=BASE/"deployed_prism_atlas_v2"
FIT=BASE/"atlas_open_relational_projector_v2"
KERNELS=dict(one=ev.MODELS,multi=BASE/"atlas_relational_multistep_v2")
CACHE=Path(os.getenv("PRISM_OPEN_DEPLOYMENT_CACHE","/tmp/prism_deployed_atlas_v2"))
POLICIES=dict(learned="policy",static="static_policy",raw="raw_policy")
SEEDS=ev.TRAIN_SEEDS


def freeze():
    cfg,q,_=ev.inputs()
    parents={str(p):ev.digest(p) for p in (ev.DEST/"config.json",ev.DEST/"queries.json.gz",ev.DEST/"prefix_audit.json.gz",
                          ev.DEST/"forecast_seal.json",FIT/"config.json")}
    ev._write(DEST/"config.json",dict(schema="prism-deployed-open-relational-factorial-v2",parents=parents,arms=POLICIES,
          r1_fit=str(FIT/"fit.json"),r1_models={n:str(p/"seed_{seed}.json") for n,p in KERNELS.items()},training_seeds=SEEDS,
          origin_rows=cfg["registered_by_track"],total=len(q["rows"]),observed_frames=21,generated_frames=50,dt_ns=.1,
          sample_seeds=cfg["sample_seeds"],draws=cfg["draws"],encoded_state_caps=cfg["caps"],
          primary="Freeze the final calibrated R1-only learned physical program once per prefix. Transfer both other task programs under the recipient budget, holding the true target fixed. Extra site uses the other static phi region. Compare with the same fixed target and the static R1 critic; zero-margin raw remains diagnostic.",
          factorial="Run each identical prepared state under its seed-paired R1 one-step and multistep dynamics. Report learned minus pure separately for each dynamics, multistep minus one separately for each representation, and within-window difference of those two differences.",
          scoring="Exact cohort, sampling order, frozen metrics and cluster bootstrap from native deployment v1. Compare historical equal-W/equal-H fixed VAR and full 21-frame VAR separately. Scores, intervals and costs per task, role and exact cost strata; one fresh protein descriptive only.",
          isolation="Freeze all decisions and all seeded paths before the new evaluator reads any future. Unseen and independent replicas retain earlier development roles. The old development results are already known. No adaptation or selection on these results. No sealed trajectory is read."))


def prepare_one(job):
    c,g,p,mode=job
    ev.CACHE=CACHE/mode
    ev.POLICY=CACHE/"policies"/f"{mode}.json"
    return mode,ev.prepare_case((c,g,p,"calibrated"))


def prepare(workers):
    fit=ev.json_file(FIT/"fit.json")
    plans=[]
    for mode,key in POLICIES.items():
        path=CACHE/"policies"/f"{mode}.json"
        path.parent.mkdir(parents=True,exist_ok=True)
        content=json.dumps(dict(policy=fit[key]),sort_keys=True,allow_nan=False)
        if path.exists() and path.read_text()!=content:raise ValueError("policy cache differs from frozen fit")
        path.write_text(content)
        plans.extend((*job,mode) for job in ev.case_jobs())
    tick=perf_counter()
    entries=defaultdict(list)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for mode,case in pool.map(prepare_one,plans):entries[mode].append(case)
    ev.packed_write(DEST/"selection.json.gz",dict(policies=entries,elapsed_s=perf_counter()-tick,
        fit_sha256=ev.digest(FIT/"fit.json"),config_sha256=ev.digest(DEST/"config.json"),workers=workers))


def selected():
    d=ev.rows_file(DEST/"selection.json.gz")
    if d["fit_sha256"]!=ev.digest(FIT/"fit.json"):raise ValueError("R1 selection weights changed")
    states={}
    registry=defaultdict(dict)
    for mode,cases in d["policies"].items():
        for c in cases:
            fname=CACHE/mode/"prepare"/f"{c['system']}_{c['replica']}.pkl"
            with fname.open("rb") as fp: batch=pickle.load(fp)
            if {(r["i"],r["signature"]) for r in c["selected"]}!=set(batch):
                raise ValueError("source states and sealed selection disagree")
            for k,p in batch.items():
                if ev.physical_signature(p)!=k[1]:raise ValueError("regenerated physical source differs")
            states.update(batch)
            for r in c["selected"]:
                key=r["arm"] if r["arm"]=="target_only" else mode+"_"+r["arm"]
                if key in registry[r["i"]] and r["signature"]!=registry[r["i"]][key]["signature"]:
                    raise ValueError("same fixed budget or physical target changed between selection policies")
                registry[r["i"]][key]=r
    return states,registry


def predict_kernel(kernel,workers,restore=False):
    cfg,q,_=ev.inputs()
    states,reg=selected()
    ev._STATES=states
    ev._CONFIG,ev._QUERIES=cfg,q
    ev.CACHE=CACHE/kernel
    ev.MODELS=KERNELS[kernel]
    groups=defaultdict(list)
    for key,p in sorted(states.items()):
        i,sig=key
        groups[q["rows"][i]["family"],p.kinds,p.retained_frames].append(key)
    jobs=[]
    for _,ids in sorted(groups.items()):
        for start in range(0,len(ids),24):jobs.append((len(jobs),ids[start:start+24]))
    tick=perf_counter()
    target=DEST/f"forecasts_{kernel}.json.gz"
    old=None
    if restore and target.is_file():
        old={b["chunk"]:b for b in ev.rows_file(target)["chunks"]}
        jobs=[(j,ids) for j,ids in jobs if old[j]["scratch_sha256"] and not (ev.CACHE/"forecast"/f"{j}.npz").is_file()]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("fork")) as pool:
        parts=list(pool.map(ev.predict_job,jobs))
    if old is not None:
        for b in parts:
            if b["forecasts"]!=old[b["chunk"]]["forecasts"] or b["scratch_sha256"]!=old[b["chunk"]]["scratch_sha256"]:
                raise ValueError("independent regenerated physical paths differ from seal")
        return
    ev.packed_write(target,dict(chunks=parts))
    ev._write(DEST/f"seal_{kernel}.json",dict(archive_sha256=ev.digest(target),selection_sha256=ev.digest(DEST/"selection.json.gz"),
         source={str(k):ev.digest(k) for k in (FIT/"fit.json",KERNELS[kernel]/"config.json",*(KERNELS[kernel]/f"seed_{s}.json" for s in SEEDS),
             Path("prism/v2/deployment.py"),Path("prism/v2/relational_dynamics.py"),Path("prism/v2/progressive_projector.py"))},
         unique_physical_states=len(states),ensembles=9*len(states),elapsed_s=perf_counter()-tick,workers=workers,
         registered_tasks=len(reg),no_new_reference_access=True))


def pair_summary(sub,model,control,match=None):
    return ev.compare_group(sub,model,control,match)


def score_kernels(workers,output=None):
    output=DEST if output is None else Path(output)
    output.mkdir(parents=True,exist_ok=True)
    from scripts import v2_benchmark_atlas_controls as controls
    for k in KERNELS:
        seal=ev.json_file(DEST/f"seal_{k}.json")
        if seal["archive_sha256"]!=ev.digest(DEST/f"forecasts_{k}.json.gz"):raise ValueError("missing sealed forecasts")
    cfg,q,_=ev.inputs()
    _,registry=selected()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        truth={i:(x,y,e) for batch in pool.map(ev.reference_case,ev.case_jobs()) for i,x,y,e in batch}
    sources={controls._window_key(r):r for r in ev.rows_file(ev.PRIOR/"targets.json.gz")["rows"]}
    previous=ev.rows_file(ev.DEST/"scored.json.gz")["rows"]
    old={controls._window_key(r):r for r in ev.rows_file(BASE/"atlas_joint_retention_v1/raw.json.gz")["rows"]}
    scores={i:{} for i in truth}
    for kernel in KERNELS:
        chunks=ev.rows_file(DEST/f"forecasts_{kernel}.json.gz")["chunks"]
        for b in chunks:
            paths=None
            if b["scratch_sha256"]:
                file=CACHE/kernel/"forecast"/f"{b['chunk']}.npz"
                if ev.digest(file)!=b["scratch_sha256"]:raise ValueError("T02 sampled path payload changed")
                with np.load(file,allow_pickle=False) as z:paths={k:z[k] for k in z.files}
            for j,(i,sig) in enumerate(b["ids"]):
                _,y,e=truth[i]
                f=q["rows"][i]["family"]
                seeded={k:ev.as_metrics(paths[k][j] if f=="T02" else v["forecast"],f,y,e)
                        for k,v in b["forecasts"][f"{i}:{sig}"].items()}
                scores[i][kernel,sig]=seeded
    norm=[]
    for i,r in enumerate(q["rows"]):
        k=controls._window_key(r)
        _,y,e=truth[i]
        if k in sources and (not np.array_equal(y,sources[k]["future"]) or e!=sources[k]["event_lead"]):
            raise ValueError("native physical reference changed")
        oldrow=previous[i]
        if controls._window_key(oldrow)!=k:raise ValueError("prior complete denominator changed")
        scalar={n:oldrow["scores"][n] for n in ("persistence","target_history_var","var21","space_rolling_fixed","four_multi",
                                      "hgb21_cdf","hgb_ema_rms3") if n in oldrow["scores"]}
        if k in old:scalar["fixed_VAR_H"]=old[k]["scores"]["target_long"]
        states,seeded={},{}
        for a,v in registry[i].items():
            states[a]={field:v[field] for field in ("signature","retained","encoded","persistent","kinds")}
            for kernel in KERNELS:
                name=kernel+"/"+a
                seeded[name]=scores[i][kernel,v["signature"]]
                scalar[name]=float(np.mean(list(seeded[name].values())))
        if abs(scalar["one/target_only"]-oldrow["scores"]["target_only"])>1e-12:
            raise ValueError("one-step pure target forecast departed from prior native projection")
        scalar["interaction"]=((scalar["multi/learned_own"]-scalar["multi/target_only"])-
                               (scalar["one/learned_own"]-scalar["one/target_only"]))
        scalar["zero"]=0.
        norm.append(dict(**{z:r[z] for z in ("system","track","replica","cluster","query","origin","family","kind")},index=i,
             event_lead=e,scores=scalar,seeded=seeded,states=states))
    ev.packed_write(output/"scored.json.gz",dict(rows=norm))
    metrics(norm,output)


def metrics(rows,output):
    groups=defaultdict(list)
    for r in rows:groups[r["track"]+"/"+r["family"]].append(r)
    out={}
    for role,sub in sorted(groups.items()):
        arm0=list(sub[0]["states"])
        comparisons={}
        for k in KERNELS:
            own=k+"/learned_own"
            for name in arm0:
                if name=="learned_own":continue
                if name=="target_only" or name.endswith("_own") or name.startswith("learned_from_"):
                    control=k+"/"+name
                    d={"all":pair_summary(sub,own,control)}
                    for label,fields in (("equal_H",("retained",)),("equal_actual",("persistent",)),("equal_encoded",("encoded",)),
                                         ("same_shape_different",("retained","encoded","persistent"))):
                        def test(r,fieldnames=fields,distinct=label=="same_shape_different"):
                            a,b=r["states"]["learned_own"],r["states"][name]
                            return all(a[f]==b[f] for f in fieldnames) and (not distinct or a["signature"]!=b["signature"])
                        d[label]=pair_summary(sub,own,control,test)
                    d["same_input"]=sum(r["states"]["learned_own"]["signature"]==r["states"][name]["signature"] for r in sub)
                    comparisons[own+" - "+control]=d
            for ctl in ("fixed_VAR_H","target_history_var","var21","four_multi","space_rolling_fixed","persistence","hgb_ema_rms3","hgb21_cdf"):
                if ctl in sub[0]["scores"]:
                    comparisons[own+" - "+ctl]={"all":pair_summary(sub,own,ctl)}
        for a in ("learned_own","target_only","raw_own","static_own"):
            comparisons["multi/one "+a]={"all":pair_summary(sub,"multi/"+a,"one/"+a)}
        comparisons["interaction"]={"all":pair_summary(sub,"interaction","zero")}
        out[role]=dict(n=len(sub),clusters=len({r["cluster"] for r in sub}),actions={a:dict(Counter(len(r["states"][a]["kinds"])-1 for r in sub))
             for a in arm0},comparisons=comparisons)
    ev._write(output/"summary.json",dict(roles=out,scored_sha256=ev.digest(output/"scored.json.gz"),reference_windows=len(rows),
        sources={str(v):ev.digest(v) for v in (DEST/"seal_one.json",DEST/"seal_multi.json",BASE/"atlas_joint_retention_v1/raw.json.gz",
            ev.PRIOR/"targets.json.gz",ev.DEST/"scored.json.gz")}))


def audit_one(job):
    kernel,mode,case,r,i,program,sig,records=job
    ev.MODELS=KERNELS[kernel]
    ev.POLICY=CACHE/"policies"/f"{mode}.json"
    out=ev.replay_one((case,r,i,program,sig,records,mode+"_policy"))
    return dict(**out,kernel=kernel)


def replay(workers):
    cfg,q,_=ev.inputs()
    _,reg=selected()
    chosen={}
    cases={(c["system"],c["replica"]):c for c in cfg["systems"]}
    for i,r in enumerate(q["rows"]):
        for mode in POLICIES:
            sig=reg[i][mode+"_own"]["signature"]
            rank=(-len(reg[i][mode+"_own"]["kinds"]),ev.key(r))
            key=r["track"],r["family"],mode
            if key not in chosen or rank<chosen[key][0]:
                chosen[key]=(rank,(mode,cases[r["system"],r["replica"]],r,i,q["programs"][r["task_sha256"]],sig))
    jobs=[]
    for k in KERNELS:
        f=DEST/f"forecasts_{k}.json.gz"
        if ev.digest(f)!=ev.json_file(DEST/f"seal_{k}.json")["archive_sha256"]:raise ValueError("mutated sealed predictions")
        d={key:rec for b in ev.rows_file(f)["chunks"] for key,rec in b["forecasts"].items()}
        jobs.extend((k,*v,d[f"{v[3]}:{v[-1]}"]) for _,v in chosen.values())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result=list(pool.map(audit_one,jobs))
    ev._write(DEST/"replay.json",dict(probes=result,verified_ensembles=sum(r["archived_full_path_hashes"] for r in result),
        cli=np.max([r["cli_max_path_error"] for r in result]).item(),before_new_reference=True,failures=[]))


def restore(workers):
    # These disposable objects contain clocks, preparation times and static PDBs. Rebuild and compare only deterministic physical records.
    fit=ev.json_file(FIT/"fit.json")
    seeds=ev.rows_file(DEST/"selection.json.gz")
    jobs={(c["system"],c["replica"]):(c,g,p) for c,g,p in ev.case_jobs()}
    need=[]
    for mode,rows in seeds["policies"].items():
        policy=CACHE/"policies"/f"{mode}.json"
        policy.parent.mkdir(parents=True,exist_ok=True)
        policy.write_text(json.dumps(dict(policy=fit[POLICIES[mode]]),sort_keys=True,allow_nan=False))
        for r in rows:
            path=CACHE/mode/"prepare"/f"{r['system']}_{r['replica']}.pkl"
            if not path.is_file():need.append(((*jobs[r["system"],r["replica"]],mode),r))
    def deterministic(c):
        return {(x["i"],x["arm"]):(x["signature"],x["mapping"]) for x in c["selected"]}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for (_,old),(_,fresh) in zip(need,pool.map(prepare_one,(job for job,_ in need)),strict=True):
            if deterministic(old)!=deterministic(fresh):raise ValueError("rebuilt selection changed")
    for k in KERNELS:predict_kernel(k,workers,restore=True)


def audit():
    from prism.v2.deployment import generate_forecasts
    from prism.v2.relational_dynamics import load_model
    from prism.v2.labels import label_future
    from scripts import v2_benchmark_atlas_context as prior
    cfg,q,_=ev.inputs()
    raw=ev.rows_file(DEST/"scored.json.gz")["rows"]
    probes=ev.json_file(DEST/"replay.json")["probes"]
    states,rows=selected()
    wanted={r["i"] for r in probes}
    jobs=[(c,[(i,r) for i,r in g if i in wanted],p) for c,g,p in ev.case_jobs() if any(i in wanted for i,_ in g)]
    truth={i:(v,t,e) for j in jobs for i,v,t,e in ev.reference_case(j)}
    max_error=0.
    for probe in probes:
        i=probe["i"]
        kernel=probe["kernel"]
        mode=probe["mode"].removesuffix("_policy")
        x,y,_=truth[i]
        f=q["rows"][i]["family"]
        p=states[i,rows[i][mode+"_own"]["signature"]]
        label=label_future(p.task,np.r_[x,y],20)
        for seed in SEEDS:
            m=load_model(KERNELS[kernel]/f"seed_{seed}.json")
            for j,ss in enumerate(cfg["sample_seeds"][f]):
                z=ev.innovations([q["rows"][i]],f,ss,cfg["draws"][f],len(p.kinds))
                paths=generate_forecasts(m,[p],innovations=z)[...,0]
                val=float(prior.score_ensembles(p.task,f,paths[:,None],[label])[0,0])
                max_error=max(max_error,abs(raw[i]["seeded"][kernel+"/"+mode+"_own"][f"{seed}_{j}"]-val))
    if max_error>1e-12:raise ValueError("independent registered loss differs from scored physical samples")
    modes=ev.rows_file(DEST/"selection.json.gz")
    prep={}
    for mode,systems in modes["policies"].items():
        totals=defaultdict(float)
        for v in systems:
            for a in v["selected"]: totals[a["arm"]]+=a["elapsed_s"]
        prep[mode]=dict(totals)
    kernels={}
    for key in KERNELS:
        chunks=ev.rows_file(DEST/f"forecasts_{key}.json.gz")["chunks"]
        kernels[key]=dict(paths=sum(len(b["ids"])*b["draws"]*9 for b in chunks),
                          worker_generate_seconds=sum(sum(b["seconds"].values()) for b in chunks),
                          wall_s=ev.json_file(DEST/f"seal_{key}.json")["elapsed_s"])
    costs=defaultdict(Counter)
    for r in raw:
        for a,state in r["states"].items():
            costs[r["track"]+"/"+r["family"]][a,tuple(state["kinds"]),tuple(state["retained"]),state["encoded"],state["persistent"]]+=1
    hist={k:[dict(arm=a,kinds=m,retained=h,encoded=c,persistent=b,n=n) for (a,m,h,c,b),n in sorted(counts.items())]
          for k,counts in sorted(costs.items())}
    ev._write(DEST/"audit.json",dict(registered_probes=len(probes),independent_scores=len(probes)*9,max_score_error=max_error,
        static_programs_all_stop=all(len(r["states"]["static_own"]["kinds"])==1 for r in raw),
        trained_clusters=30,fresh_protein="1ptq_A",frozen_primary_windows=len(raw),reference_sha256=ev.digest(DEST/"scored.json.gz"),
        native_overlap_audit=ev.digest(ev.DEST/"audit.json"),selection_wall_s=modes["elapsed_s"],
        synchronous_projection_worker_s=prep,generation=kernels,state_costs=hist))


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("stage",choices=["freeze","prepare","one","multi","replay","score","audit","restore-cache"])
    ap.add_argument("--workers",type=int,default=12)
    ap.add_argument("--output",type=Path,help="place independently rescored artifacts in a separate directory")
    args=ap.parse_args()
    if args.stage=="freeze":freeze()
    elif args.stage=="prepare":prepare(args.workers)
    elif args.stage in KERNELS:predict_kernel(args.stage,args.workers)
    elif args.stage=="replay":replay(args.workers)
    elif args.stage=="audit":audit()
    elif args.stage=="restore-cache":restore(args.workers)
    else:score_kernels(args.workers,args.output)
