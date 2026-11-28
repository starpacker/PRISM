"""Five R1 group-held tests of allocating the fourth Q3 state to space or time."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from prism.metrics import path_metrics
from prism.v3.q3_contact_network import ROLES, contact_values
from prism.v3.q3_fourth_state import TEMPORAL, fit_fourth, generate_fourth
from prism.v3.q3_free_dynamics import fit_contact_kernel, forecast_contact
from scripts import v3_rollout_atlas_q3_memory as fixed


q3 = fixed.q3
DEST = q3.DEST.with_name("atlas_v3_q3_fourth_state_v1")
CONFIG, TRACE_SEAL, PRED, SCORES, SUMMARY, AUDIT = (DEST / name for name in (
    "config.json","traces.json","predictions.json","scores.json.gz","summary.json","audit.json"))
ARMS = ("memory3","memory3_constant","time","space","space_init_swap","space_swap_refit","space_no_feedback","space_probe",
        *TEMPORAL,*ROLES)
CONTRASTS = (("space","time"),("space","memory3"),("space","memory3_constant"),("time","memory3"),
             ("space","space_init_swap"),("space","space_swap_refit"),("space","space_no_feedback"),("space","space_probe"),
             *((name,"memory3") for name in (*TEMPORAL,*ROLES)))
DIGEST, WRITE, READZ = q3.DIGEST, q3.WRITE, q3.READZ


def freeze():
    old,_ = q3.registered()
    past,_,_=fixed.registered()
    actions = fixed.memory.READZ(fixed.memory.PRED)["folds"]
    sources = (q3.CONFIG,q3.CATALOG,q3.PREFIX,q3.LABELS,fixed.CONFIG,fixed.TRAIN,fixed.memory.PRED,
               Path(__file__),Path("prism/v3/q3_fourth_state.py"),Path("prism/v3/q3_free_dynamics.py"),
               Path("prism/v3/physical_moment_memory.py"),Path("prism/v3/q3_contact_network.py"),Path("prism/metrics.py"))
    WRITE(CONFIG,dict(commit=q3.support.git("rev-parse","HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())):DIGEST(p) for p in sources},
        folds=old["folds"],observed=old["observed"],stride_ns=old["stride_ns"],horizon=old["horizon"],
        seed=past["seed"],seeds=past["seeds"],draws=past["draws"],lags=past["lags"],
        half=past["half_lives"],medium=.45,ridge=past["ridge"],pooling=past["pooling"],recursions=past["recursions"],
        bootstrap_draws=5000,arms=ARMS,representation_roles={str(r["held"]):r["spatial"] for r in actions},
        dynamic_bytes={a:24 if a.startswith("memory3") else 32 for a in ARMS},
        primary="Original 5 ns Q3 W1 divided by training scale, plus ACF RMSE, averaged. Use exactly the prior "
                "nonoverlapping windows in 120 R1 groups. Fit three folds, select the best time and space roles "
                "separately on one calibration fold, then score models without refitting on the fifth fold.",
        dynamics="Same causal Q3 means in every layout. Time uses a third EMA or weighted variance. Space keeps "
                 "one executable centered native/off-network contact statistic and samples it jointly with Q3. "
                 "Compare refitted same-operator address swaps, fixed-weight initialization swaps, and removal "
                 "of the spatial-to-target drift coefficient with the auxiliary still carried. Two "
                 "independent normals share the Q3 component across all arms. Same physically bounded support.",
        gate="Advance spatial candidates only if >=5% lower primary risk than both three-scalar memory and "
             "matched four-scalar time, with cluster-paired intervals below zero and control evidence against "
             "same-operator refitted swaps. Nonfinite or unavailable cases are reported and cannot pass. "
             "This is training-only group-held evidence. Development and confirmation are untouched."))


def registered():
    cfg=q3.base.read(CONFIG)
    if any(DIGEST(Path(p))!=hash_ for p,hash_ in cfg["sources"].items()):
        raise ValueError("Q3 fourth-state prerequisites changed")
    return cfg,q3.registered()[1]


def trace_case(job):
    root,case,record,original=job
    started=perf_counter()
    _,mass,ids,addresses=q3.read_reference(root,case)
    replica,stride=q3.base.kernel.geometry(root,case)
    x=q3.measured_centers(replica,stride,mass,ids)
    queries={}
    for spec,reference in zip(record["records"],original["queries"],strict=True):
        target,edges=fixed.counts(x,spec,addresses)
        if spec["task"]["name"]!=reference["task"] or edges!=reference["edges"] or target.tolist()!=reference["counts"]:
            raise ValueError("native Q3 scalar differs from the archived R1 kernel input")
        auxiliary={}
        for role,pair in spec["contexts"].items():
            auxiliary[role]={}
            for variant in ("actual","swap"):
                binding=pair[variant]
                if [[addresses[i],addresses[j]] for i,j in binding["pairs"]]!=binding["addresses"]:
                    raise ValueError("auxiliary pair atom address changed")
                physical=contact_values(x,binding["pairs"],cutoff=spec["task"]["threshold_nm"],operator=pair["operator"])
                auxiliary[role][variant]=dict(centered=(physical-binding["reference"]).tolist(),reference=binding["reference"])
        queries[reference["task"]]=dict(target=target.tolist(),edges=edges,auxiliary=auxiliary)
    if q3.base.coverage._tag(replica.path)!=case["xtc_stat"]:
        raise ValueError("Q3 R1 XTC changed while projecting")
    return dict(system=case["system"],cluster=case["cluster"],queries=queries,seconds=perf_counter()-started)


def trace_path(fold):
    return DEST/f"trace_{fold}.json.gz"


def trace(workers):
    cfg,cases=registered()
    q3.committed(CONFIG)
    root=q3.base.deploy.source_root()
    catalog={r["cluster"]:r for r in READZ(q3.CATALOG)["rows"]}
    original={r["cluster"]:r for r in READZ(fixed.TRAIN)["rows"]}
    started=perf_counter()
    rows=q3.support.parallel(trace_case,((root,c,catalog[c["cluster"]],original[c["cluster"]]) for c in cases),workers)
    for i in range(5):
        q3.seal(trace_path(i),dict(config=DIGEST(CONFIG),rows=[r for r in rows if cfg["folds"][r["cluster"]]==i]))
    WRITE(TRACE_SEAL,dict(config=DIGEST(CONFIG),files={str(trace_path(i)):DIGEST(trace_path(i)) for i in range(5)},
                          wall_s=perf_counter()-started,worker_s=sum(r["seconds"] for r in rows),workers=workers))


def traces(folder):
    return READZ(trace_path(folder))["rows"]


def train_models(cfg,rows):
    entries=[entry for row in rows for entry in row["queries"].values()]
    inputs=[(np.asarray(e["target"])/e["edges"],e["edges"]) for e in entries]
    kw=dict(width=cfg["observed"],ridge=cfg["ridge"],pooling=cfg["pooling"],recursions=cfg["recursions"])
    base=fit_contact_kernel(inputs,"moments3",dt_ns=cfg["stride_ns"],half_lives=cfg["half"],**kw)
    all_={}
    for action in TEMPORAL:
        all_[action]=fit_fourth([(q,n,None) for q,n in inputs],action,dt=cfg["stride_ns"],
                               half=cfg["half"],medium=cfg["medium"],**kw)
    for action in ROLES:
        for variant in ("actual","swap"):
            work=[(q,n,e["auxiliary"][action][variant]["centered"]) for (q,n),e in zip(inputs,entries,strict=True)
                  if action in e["auxiliary"]]
            all_[f"{action}/{variant}"]=fit_fourth(work,action,dt=cfg["stride_ns"],half=cfg["half"],
                                                  medium=cfg["medium"],**kw)
    scale=float(np.median([q.std() for q,_ in inputs]))
    if not scale>0:
        raise ValueError("Q3 fold has no fitted physical variation")
    return dict(base=base,models=all_,scale=scale)


def context_at(entry,static,origins):
    variants={}
    for role in ROLES:
        if "auxiliary" in entry and role in entry["auxiliary"]:
            variants[role]={a:dict(values=np.asarray(info["centered"])[origins],reference=info["reference"])
                            for a,info in entry["auxiliary"][role].items()}
        if "context" in entry and role in entry["context"]:
            index={value:i for i,value in enumerate(entry["starts"])}
            take=[index[t] for t in origins]
            variants[role]={a:dict(values=np.asarray(v)[take],reference=static["contexts"][role][a]["reference"])
                            for a,v in entry["context"][role].items()}
    return variants


def one_arm(model,snapshot,action,variant,past,noise,refit=False):
    if action.startswith("memory3"):
        return forecast_contact(snapshot["base"],past,model["edges"],noise[...,0],
                                state_noise=action=="memory3"),dict(aux_updates=0,aux_clips=0)
    if action in TEMPORAL:
        return generate_fourth(snapshot["models"][action],past,model["edges"],noise)
    if action not in model["variants"]:
        return one_arm(model,snapshot,"memory3",None,past,noise)
    spatial_variant="actual" if variant=="no_feedback" else variant
    info=model["variants"][action][spatial_variant]
    key=f"{action}/{'swap' if refit else 'actual'}"
    kernel=snapshot["models"][key]
    if variant=="no_feedback":
        coef=[list(row) for row in kernel["coef"]]
        coef[-1][0]=0.
        kernel=kernel|{"coef":coef}
    return generate_fourth(kernel,past,model["edges"],noise,aux_start=info["values"],reference=info["reference"])


def forecast_query(cfg,snapshot,row,entry_catalog,query,origins,actions):
    label=entry_catalog["task"]["name"]
    edges=len(entry_catalog["task"]["pairs"])
    if "observed" in query:
        index={t:i for i,t in enumerate(query["starts"])}
        past=np.asarray(query["observed"])[[index[t] for t in origins]]
    else:
        indices=np.asarray(origins)[:,None]-np.arange(cfg["observed"]-1,-1,-1)
        past=np.asarray(query["target"])[indices]/edges
    descriptor=dict(edges=edges,variants=context_at(query,entry_catalog,origins))
    shape=(len(origins),cfg["draws"],cfg["horizon"],2)
    generated=[]
    diagnostics=Counter()
    elapsed=Counter()
    for seed in cfg["seeds"]:
        noise=np.random.default_rng(q3.paired.seed_for(row["cluster"],label,seed)).standard_normal(shape)
        seed_paths=[]
        for arm,(action,variant,refit) in actions.items():
            tick=perf_counter()
            result,cost=one_arm(descriptor,snapshot,action,variant,past,noise,refit)
            elapsed[arm]+=perf_counter()-tick
            seed_paths.append(result)
            diagnostics[f"{arm}/fallback"]+=int(action in ROLES and action not in descriptor["variants"])
            for key,value in cost.items():
                diagnostics[f"{arm}/{key}"]+=value
        generated.append(np.stack(seed_paths))
    return np.stack(generated),dict(diagnostics),dict(elapsed)


def metrics(cfg,generated,truth,edges,scale):
    result=path_metrics(truth/edges,generated/edges,scale,cfg["lags"])
    w1,acf=result["w1_normalized"],result["acf_rmse"]
    return result | {"primary":None if w1 is None or acf is None else (w1+acf)/2}


def evaluate_calibration(cfg,snapshot,data,static,origins):
    actions={name:(name,"actual",False) for name in (*TEMPORAL,*ROLES)}
    by_arm={name:[] for name in actions}
    for row in data:
        for item in static[row["cluster"]]["records"]:
            name=item["task"]["name"]
            q=row["queries"][name]
            grid=origins[row["cluster"],name]
            rng=np.asarray(grid)[:,None]+np.arange(1,cfg["horizon"]+1)
            truth=np.asarray(q["target"])[rng]
            paths,_,_=forecast_query(cfg,snapshot,row,item,q,grid,actions)
            for seed in paths:
                for arm,counts in zip(actions,seed,strict=True):
                    value=metrics(cfg,counts,truth,q["edges"],snapshot["scale"])["primary"]
                    if value is not None:
                        by_arm[arm].append((row["cluster"],value))
    return {a:dict(risk=float(q3.support.equal_clusters(rows).mean()),finite=len(rows)) for a,rows in by_arm.items()}


def evaluation_actions(time,space,probe):
    actions=dict(memory3=("memory3",None,False),memory3_constant=("memory3_constant",None,False),
        time=(time,"actual",False),space=(space,"actual",False),space_init_swap=(space,"swap",False),
        space_swap_refit=(space,"swap",True),space_no_feedback=(space,"no_feedback",False),
        space_probe=(probe,"actual",False))
    actions.update({name:(name,"actual",False) for name in (*TEMPORAL,*ROLES)})
    return actions


def predict_job(job):
    cfg,held,prefix,static,origins=job
    started=perf_counter()
    calibration=(held+1)%5
    fit=[row for f in range(5) if f not in (held,calibration) for row in traces(f)]
    held_groups={r["cluster"] for r in prefix}
    tune=traces(calibration)
    if held_groups & {r["cluster"] for r in fit+tune}:
        raise ValueError("Q3 fourth-state model read its held trajectory")
    snapshot=train_models(cfg,fit)
    chosen=evaluate_calibration(cfg,snapshot,tune,static,origins)
    # Compare only scores using the same calibration denominator.
    if len({data["finite"] for data in chosen.values()})!=1:
        raise ValueError("calibration metric availability differs by layout")
    time=min(TEMPORAL,key=lambda a:chosen[a]["risk"])
    space=min(ROLES,key=lambda a:chosen[a]["risk"])
    actions=evaluation_actions(time,space,cfg["representation_roles"][str(held)])
    ids,combined=[],[]
    totals,elapsed=Counter(),Counter()
    for row in prefix:
        catalog={r["task"]["name"]:r for r in static[row["cluster"]]["records"]}
        for q in row["queries"]:
            generated,stats,cost=forecast_query(cfg,snapshot,row,catalog[q["task"]],q,q["scored"],actions)
            combined.append(generated)
            totals.update(stats)
            elapsed.update(cost)
            ids.append([row["cluster"],q["task"],q["scored"]])
    model=DEST/f"fit_{held}.json.gz"
    file=DEST/f"paths_{held}.npz"
    q3.seal(model,dict(snapshot=snapshot,time=time,space=space))
    with file.open("xb") as stream:
        np.savez_compressed(stream,counts=np.stack(combined))
    return dict(held=held,calibration=calibration,fit_groups=sorted({r["cluster"] for r in fit}),
        cal_groups=sorted({r["cluster"] for r in tune}),file=str(file),file_sha256=DIGEST(file),model=str(model),
        model_sha256=DIGEST(model),ids=ids,time=time,space=space,calibration_scores=chosen,cost=elapsed,
        diagnostics=totals,seconds=perf_counter()-started)


def predict(workers):
    cfg,_=registered()
    q3.committed(CONFIG,TRACE_SEAL,*(trace_path(i) for i in range(5)))
    trace_manifest=q3.base.read(TRACE_SEAL)
    if any(DIGEST(Path(f))!=h for f,h in trace_manifest["files"].items()):
        raise ValueError("Q3 observed spatial traces changed")
    prefixes=READZ(q3.PREFIX)["rows"]
    static={r["cluster"]:r for r in READZ(q3.CATALOG)["rows"]}
    origins={(r["cluster"],q["task"]):q["scored"] for r in prefixes for q in r["queries"]}
    jobs=((cfg,f,[r for r in prefixes if cfg["folds"][r["cluster"]]==f],static,origins) for f in range(5))
    started=perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        folds=list(pool.map(predict_job,jobs))
    WRITE(PRED,dict(config=DIGEST(CONFIG),trace=DIGEST(TRACE_SEAL),folds=folds,workers=workers,
                    wall_s=perf_counter()-started,worker_s=sum(f["seconds"] for f in folds)))


def summarize(cfg,rows):
    pairs={}
    for r in rows:
        pairs.setdefault((r["cluster"],r["task"],r["seed"]),{})[r["arm"]]=r
    valid=[p for p in pairs.values() if all(p[a]["primary"] is not None for a in ARMS)]
    values=q3.support.equal_clusters((p["space"]["cluster"],[p[a]["primary"] for a in ARMS]) for p in valid)
    rng=np.random.default_rng(cfg["seed"])
    index=rng.integers(len(values),size=(cfg["bootstrap_draws"],len(values)))
    sampled=values[index].mean(1)
    means=values.mean(0)
    summary={}
    for a,b in CONTRASTS:
        i,j=ARMS.index(a),ARMS.index(b)
        summary[f"{a}-{b}"]=dict(delta=float(means[i]-means[j]),relative_gain=float(1-means[i]/means[j]),
            ci=np.quantile(sampled[:,i]-sampled[:,j],[.025,.975]).tolist())
    metrics_={}
    for a in ARMS:
        sample=[p[a] for p in valid]
        metrics_[a]={f:float(q3.support.equal_clusters((r["cluster"],r[f]) for r in sample).mean())
                     for f in ("primary","w1_normalized","acf_rmse","path_energy_normalized")}
    return dict(metrics=metrics_,paired=summary,common_finite=len(valid),attempted_pairs=len(pairs),
                clusters=len(values),windows=sum(r["windows"] for r in rows if r["arm"]==ARMS[0] and r["seed"]==cfg["seeds"][0]),
                failed_paths=sum(r["failed_paths"] for r in rows))


def score():
    cfg,_=registered()
    seal=q3.base.read(PRED)
    q3.committed(PRED,*(Path(f["file"]) for f in seal["folds"]))
    if (seal["config"],seal["trace"]) != (DIGEST(CONFIG),DIGEST(TRACE_SEAL)):
        raise ValueError("fourth-state predictions changed lineage")
    labels={(r["cluster"],q["task"]):dict(zip(q["starts"],q["truth"],strict=True))
            for r in READZ(q3.LABELS)["rows"] for q in r["queries"]}
    catalog={(r["cluster"],q["task"]["name"]):len(q["task"]["pairs"])
             for r in READZ(q3.CATALOG)["rows"] for q in r["records"]}
    rows=[]
    started=perf_counter()
    for f in seal["folds"]:
        if DIGEST(Path(f["file"]))!=f["file_sha256"] or DIGEST(Path(f["model"]))!=f["model_sha256"]:
            raise ValueError("sealed Q3 prediction or physical model changed")
        seen=set(f["fit_groups"])|set(f["cal_groups"])
        scale=READZ(Path(f["model"]))["snapshot"]["scale"]
        with np.load(f["file"]) as archive:
            for (cluster,task,origins),paths in zip(f["ids"],archive["counts"],strict=True):
                if cluster in seen or cfg["folds"][cluster]!=f["held"]:
                    raise ValueError("held series accidentally entered fitting or calibration")
                edges=catalog[cluster,task]
                future=np.rint(edges*np.asarray([labels[cluster,task][t] for t in origins])).astype(int)
                for seed,one in zip(cfg["seeds"],paths,strict=True):
                    for arm,counts in zip(ARMS,one,strict=True):
                        rows.append(dict(cluster=cluster,task=task,windows=len(origins),seed=seed,arm=arm,
                                         **metrics(cfg,counts,future,edges,scale)))
    q3.seal(SCORES,rows)
    WRITE(SUMMARY,dict(score=DIGEST(SCORES),forecast=DIGEST(PRED),result=summarize(cfg,rows),wall_s=perf_counter()-started))


def verify():
    cfg,_=registered()
    seal=q3.base.read(PRED)
    prefixes={(row["cluster"],q["task"]):(row,q) for row in READZ(q3.PREFIX)["rows"] for q in row["queries"]}
    static={(r["cluster"],q["task"]["name"]):q for r in READZ(q3.CATALOG)["rows"] for q in r["records"]}
    raw=READZ(SCORES)
    saved=q3.base.read(SUMMARY)
    if (saved["result"],saved["score"],saved["forecast"])!=(summarize(cfg,raw),DIGEST(SCORES),DIGEST(PRED)):
        raise ValueError("Q3 replay did not reconstruct the summarized scores")
    n=0
    for f in seal["folds"]:
        model_file=Path(f["model"])
        if DIGEST(model_file)!=f["model_sha256"]:
            raise ValueError("Q3 checkpoint did not match")
        model=READZ(model_file)
        actions=evaluation_actions(model["time"],model["space"],cfg["representation_roles"][str(f["held"])])
        with np.load(f["file"]) as packed:
            for (c,t,origins),prior in zip(f["ids"],packed["counts"],strict=True):
                row,q=prefixes[c,t]
                actual,_,_=forecast_query(cfg,model["snapshot"],row,static[c,t],q,origins,actions)
                np.testing.assert_array_equal(actual,prior)
                n+=actual.size
    WRITE(AUDIT,dict(exact=True,native_prediction_source="Previously sealed Q3 R1 prefixes",exact_generated_counts=n,
                     score_rows=len(raw),folds=len(seal["folds"])))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","trace","predict","score","verify"))
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    if args.stage in ("trace","predict"):
        {"trace":trace,"predict":predict}[args.stage](args.workers)
    else:
        {"freeze":freeze,"score":score,"verify":verify}[args.stage]()
