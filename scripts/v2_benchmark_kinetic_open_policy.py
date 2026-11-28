"""Train an empirical VAMP-2 surrogate on R1 only and score it on the open-projector deployment cohort."""
from argparse import ArgumentParser
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import json
import numpy as np

from scripts import v2_evaluate_deployed_prism as ev
from scripts import v2_evaluate_open_relational as open_eval
from scripts import v2_train_open_relational_projector as training
from scripts import v2_train_progressive_projector as critic
from scripts import v2_benchmark_atlas_multitask as joint
from prism.v2.operators import execute

DEST=ev.BASE/"atlas_native_kinetic_projector_v1"
ORIGINAL=training.OUT
CACHE=Path("/tmp/prism_native_kinetic_projector_v1")
MASK=(3,4,16,17,25,41,49)
LAG=5


def freeze():
    paths=[ORIGINAL/"config.json",ORIGINAL/"fit.json",open_eval.DEST/"config.json",ev.DEST/"queries.json.gz",
           Path("prism/v2/progressive_projector.py"),Path(__file__)]
    ev._write(DEST/"config.json",dict(schema="R1-empirical-kinetic-open-projector-v1",parents={str(p):ev.digest(p) for p in paths},
        objective="Empirical rank-one VAMP-2 on the current physical mapping. Circular targets use sin/cos, linear coordinates retain physical values. Standardize dimensions on the fit segment, ridge relative to covariance (1e-6). Learn canonical directions on one contiguous half of an R1 trajectory, score the squared correlation on the independently held other half, then reverse. Separately construct lagged pairs within each real 100-ps trace and half, fixed lag=5 steps (0.5ns).",
        candidates="Identical bounded graph-derived first/second auxiliary candidates and program supports as the closed R1 open projective benchmark. Forecast history and W caps identical. Score spatial slow modes without delay embedding. No downstream event or prediction loss enters the kinetic fit.",
        transfer="Use physical features on the observed prefix for the same grouped-fold gain critic; zero task direction, horizon, dwell and threshold-dependent margins. A declared physical target is still supplied. Learn thresholds by five R1 cluster held-out kinetic scores. No fit on development.",
        benchmark="Identical 962 common origins at T02/T04/T11 plus 28 extra protein-regions. Use fixed final multistep kernel, three training and three sampling seeds, equal W/caps and all frozen metrics. Compare R1 kinetic policy against deployed R1 task-utility policy, fixed target and same-H historical VAR. Triplet comparisons and exact realized H/actual storage fractions. Native prefixes only until all predicted paths sealed.",
        original_method="Published native harmonic model trace score is reproduced independently in vamp_author_v1. This experiment is an empirical VAMP-2 PRISM adaptation, including a transferable R1 regression critic for unseen proteins; the author Gaussian model and its trace objective are separate."))


def kinetic_value(features):
    features=np.asarray(features,dtype=float)
    halves=np.array_split(features,2)
    scored=[]
    for a,b in (halves,halves[::-1]):
        z=a.std(axis=0)
        z=np.where(z>1e-12,z,1.)
        x,y=a[:-LAG]/z,a[LAG:]/z
        x=x-x.mean(0); y=y-y.mean(0)
        def whitener(v):
            c=v.T@v/len(v)
            val,vec=np.linalg.eigh(c)
            regular=1e-6*max(1.,float(np.trace(c)/len(c)))
            return (vec/np.sqrt(np.maximum(val,0.)+regular))@vec.T
        px,py=whitener(x),whitener(y)
        u,_,v=np.linalg.svd(px@(x.T@y/len(x))@py,full_matrices=False)
        vx,vy=(b[:-LAG]/z)@(px@u[:,0]),(b[LAG:]/z)@(py@v[0])
        vx-=vx.mean();vy-=vy.mean()
        denom=np.linalg.norm(vx)*np.linalg.norm(vy)
        scored.append(float((vx@vy/denom)**2) if denom>1e-12 else 0.)
    return float(np.mean(scored))


def train_case(source):
    cfg=ev.json_file(ORIGINAL/"config.json")
    _,case,_,_,_=source
    if case["track"]!="train" or case["replica"]!=1 or case["cluster"] not in cfg["training_cluster_folds"]:
        raise ValueError("kinetic learning requires only the 30 registered R1 clusters")
    started=perf_counter()
    filename=case["system"]+".json.gz"
    # Read observed features only. Never copy task utility labels, task forecasts, or path scores into this fit.
    original=training.second.read_gzip(ORIGINAL/"jobs"/filename)["rows"]
    known={training.controls._window_key(r["identity"]):r for r in original}
    shared,native=training.base.projected_case(source)
    ref=shared.projected.reference
    out=[]
    for q in joint.batches(shared):
        start=q.starts[0]
        prefix=replace(native,xyz_nm=native.xyz_nm[start-20:start+1])
        rules,library,_=training.graph(q,ref,prefix)
        values={k:execute(c.node,native)[:,None] for k,c in library.items()}
        x=q.target
        if len(x)!=native.n_frames:raise ValueError("kinetic trace length differs from registered native point")
        values["target"]=np.stack([np.sin(x),np.cos(x)],axis=1) if q.family=="T02" else x[:,None]
        utility={name:kinetic_value(np.column_stack([values["target"],*(values[training.node_id(c)] for c in aux)]))
                 for name,aux in rules.items()}
        for ident in training.spacetime.batch_ids(shared.projected,q):
            row=known[training.controls._window_key(ident)]
            fs=[]
            for feature in row["features"]:
                a={k:feature[k] for k in ("stage","source","destination","signature")}
                x=np.array(feature["features"])
                x[list(MASK)]=0.
                a.update(features=x.tolist(),gain=utility[a["destination"]]-utility[a["source"]])
                fs.append(a)
            if set(utility)!={"target",*(v["destination"] for v in fs)}:
                raise ValueError("kinetic and task-utility action banks differ")
            out.append(dict(identity=ident,fold=cfg["training_cluster_folds"][case["cluster"]],features=fs,loss={k:1.-v for k,v in utility.items()}))
    if len(out)!=len(known):raise ValueError("incomplete same-R1 training features")
    ev.packed_write(DEST/"r1"/filename,dict(system=case["system"],cluster=case["cluster"],rows=out,elapsed_s=perf_counter()-started))
    return len(out)


def train(workers):
    tick=perf_counter()
    sources=critic.training_sources(ev.json_file(ORIGINAL/"config.json"))
    (DEST/"r1").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:counts=list(pool.map(train_case,sources))
    inputfiles=sorted((DEST/"r1").glob("*.json.gz"))
    rows=[r for f in inputfiles for r in ev.rows_file(f)["rows"]]
    if sum(counts)!=len(rows) or len(rows)!=687 or len(inputfiles)!=30:raise ValueError("training denominator changed")
    scales={f:1. for f in ev.CAPS}
    policy,grid=critic.fit_policy(rows,scales)
    for m in policy["models"].values():
        if np.max(np.abs(np.array(m["coef"])[list(MASK)]))>1e-12:raise ValueError("task-semantic columns leaked into fitted kinetic policy")
    ev._write(DEST/"fit.json",dict(config_sha256=ev.digest(DEST/"config.json"),policy=training.versioned(policy),grid=grid,
        train_counts=counts,transfer_critic_clusters=len({r["identity"]["cluster"] for r in rows}),variables_are_physical=True,
        folds=sorted({r["fold"] for r in rows}),elapsed_s=perf_counter()-tick,input_sha256={p.name:ev.digest(p) for p in inputfiles}))


def setup():
    open_eval.DEST=DEST
    open_eval.FIT=DEST
    open_eval.CACHE=CACHE
    open_eval.POLICIES={"kinetic":"policy"}


def replay(workers):
    setup()
    open_eval.KERNELS={"multi":open_eval.KERNELS["multi"]}
    open_eval.replay(workers)


def score(workers):
    from scripts import v2_benchmark_atlas_controls as controls
    from scripts import v2_benchmark_atlas_context as evtrial
    from prism.v2.labels import label_future
    from prism.v2.deployment import generate_forecasts
    from prism.v2.relational_dynamics import load_model
    cfg,q,_=ev.inputs()
    old=ev.rows_file(open_eval.DEST/"scored.json.gz")["rows"]
    setup()
    states,registry=open_eval.selected()
    seal=ev.json_file(DEST/"seal_multi.json")
    if seal["archive_sha256"]!=ev.digest(DEST/"forecasts_multi.json.gz") or not (DEST/"replay.json").exists():
        raise ValueError("new kinetic prediction and independent pre-reference replay must be sealed")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        truth={i:(x,y,e) for block in pool.map(ev.reference_case,ev.case_jobs()) for i,x,y,e in block}
    native={controls._window_key(r):r for r in ev.rows_file(ev.PRIOR/"targets.json.gz")["rows"]}
    blocks=ev.rows_file(DEST/"forecasts_multi.json.gz")["chunks"]
    results={}
    for b in blocks:
        paths=None
        if b["scratch_sha256"]:
            f=CACHE/"multi"/"forecast"/f"{b['chunk']}.npz"
            if ev.digest(f)!=b["scratch_sha256"]:raise ValueError("kinetic T02 payload changed")
            with np.load(f,allow_pickle=False) as file:paths={v:file[v] for v in file.files}
        for j,(i,sig) in enumerate(b["ids"]):
            _,y,e=truth[i]; family=q["rows"][i]["family"]
            results[i,sig]={k:ev.as_metrics(paths[k][j] if paths is not None else v["forecast"],family,y,e)
                 for k,v in b["forecasts"][f"{i}:{sig}"].items()}
    rows=[]
    for i,r in enumerate(q["rows"]):
        _,y,e=truth[i];k=controls._window_key(r)
        if k in native and (e!=native[k]["event_lead"] or not np.array_equal(y,native[k]["future"])):
            raise ValueError("native future or evt differs from original")
        reg=registry[i]
        seeded={a:results[i,b["signature"]] for a,b in reg.items()}
        scores={a:float(np.mean(list(v.values()))) for a,v in seeded.items()}
        if scores['target_only']!=old[i]['scores']['multi/target_only']:raise ValueError("same-window fixed control changed")
        scores['task_utility']=old[i]['scores']['multi/learned_own']
        for name in ('fixed_VAR_H','target_history_var','var21','four_multi'):
            if name in old[i]['scores']:scores[name]=old[i]['scores'][name]
        physical={a:{f:b[f] for f in ('signature','retained','encoded','persistent','kinds')} for a,b in reg.items()}
        physical["task_utility"]=old[i]["states"]["learned_own"]
        rows.append(dict(**{k:r[k] for k in ('system','track','cluster','replica','origin','query','family')},event_lead=e,
                 index=i,seeded=seeded,scores=scores,states=physical))
    groups=defaultdict(list)
    for r in rows:groups[r["track"]+"/"+r["family"]].append(r)
    table={}
    for key,g in sorted(groups.items()):
        c={}
        for control in (set(g[0]["scores"])-{"kinetic_own"}):
            c[control]=dict(all=ev.compare_group(g,"kinetic_own",control))
            if control not in g[0]["states"]:continue
            for label,keys in (("equal_H",("retained",)),("equal_physical",("persistent",)),("equal_encoded",("encoded",)),
                               ("equal_cost_different",("encoded","persistent","retained"))):
                def eligible(r,fields=keys,diff=label=="equal_cost_different"):
                    x,z=r["states"]["kinetic_own"],r["states"][control]
                    return all(x[v]==z[v] for v in fields) and (not diff or x["signature"]!=z["signature"])
                c[control][label]=ev.compare_group(g,"kinetic_own",control,eligible)
        table[key]=dict(n=len(g),clusters=len({r["cluster"] for r in g}),comparisons=c,
            actions=dict(Counter(len(r["states"]["kinetic_own"]["retained"])-1 for r in g)))
    independent=0.;checks=0
    for p in ev.json_file(DEST/"replay.json")["probes"]:
        i=p["i"];r=q["rows"][i];f=r["family"]; x,y,_=truth[i]
        state=states[i,registry[i]["kinetic_own"]["signature"]]
        label=label_future(state.task,np.r_[x,y],20)
        for seed in ev.TRAIN_SEEDS:
            model=load_model(open_eval.KERNELS["multi"]/f"seed_{seed}.json")
            for si,ss in enumerate(cfg["sample_seeds"][f]):
                z=ev.innovations([r],f,ss,cfg["draws"][f],len(state.kinds))
                paths=generate_forecasts(model,[state],innovations=z)[...,0]
                true=float(evtrial.score_ensembles(state.task,f,paths[:,None],[label])[0,0])
                independent=max(independent,abs(true-rows[i]["seeded"]["kinetic_own"][f"{seed}_{si}"]))
                checks+=1
    if independent>1e-12:raise ValueError("independent archived score mismatch")
    ev.packed_write(DEST/"scored.json.gz",dict(rows=rows))
    ev._write(DEST/"summary.json",dict(roles=table,scored_sha256=ev.digest(DEST/"scored.json.gz"),
          native_independent_scores=checks,max_score_delta=independent,failures=[],
          total_paths=sum(len(b["ids"])*9*b["draws"] for b in blocks),
          selection_wall_s=ev.rows_file(DEST/"selection.json.gz")["elapsed_s"],
          synchronized_generation_worker_s=sum(sum(b["seconds"].values()) for b in blocks)))


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("stage",choices=["freeze","train","prepare","forecast","replay","score"])
    ap.add_argument("--workers",type=int,default=8)
    args=ap.parse_args()
    if args.stage=="freeze":freeze()
    elif args.stage=="train":train(args.workers)
    elif args.stage=="replay":replay(args.workers)
    elif args.stage=="score":score(args.workers)
    else:
        setup()
        if args.stage=="prepare":open_eval.prepare(args.workers)
        else:open_eval.predict_kernel("multi",args.workers)
