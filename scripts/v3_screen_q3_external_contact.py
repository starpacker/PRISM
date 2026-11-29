"""Compare Q3 off-target geometry and temporal memory around the strong compact anchor."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from prism.v3 import q3_external_contact as external
from prism.v3.q3_contact_partition import bind_partitions
from prism.v3.q3_partition_memory import validate_counts
from scripts import v3_screen_q3_anchored_bundle as previous

q3, memory, local, packed, temporal = previous.q3, previous.memory, previous.local, previous.prior, previous.anchor
fixed = local.fixed
READZ, WRITE, DIGEST = previous.READZ, previous.WRITE, previous.DIGEST
DEST = previous.DEST.with_name("atlas_v3_q3_external_contact_v1")
CONFIG, PROJECTED, PRED, RAW, SUMMARY, AUDIT = (DEST/name for name in (
    "config.json","projected.json.gz","predictions.json","scores.json.gz","summary.json","audit.json"))
EXTERIOR = ("margin","directed","swap")
ARMS = (*EXTERIOR,"time","zero")
REFS = ("fixed_specialist","toggle_specialist","old_time")
STRATEGIES = ("external_or_zero","all_or_zero")


def freeze():
    original = packed.config()
    source = local.checked()
    paths = (Path(__file__).resolve().relative_to(Path.cwd()),Path(external.__file__),Path(temporal.__file__),
             packed.CONFIG,packed.RAW,local.CONFIG,local.PRED,local.PREFIX,fixed.CATALOG,
             *(local.traces_file(i) for i in range(5)),q3.LABELS,
             *(Path(f[key]) for f in source["folds"] for key in ("model","paths")))
    keys = ("folds","observed","stride_ns","horizon","seed","seeds","draws","lags","ridge","recursions",
            "bootstrap_draws","minimum_relative_gain")
    WRITE(CONFIG,dict(**{k:original[k] for k in keys},
        commit=q3.support.git("rev-parse","HEAD"),sources={str(p):DIGEST(p) for p in paths},
        budget_bytes=30,anchor_bytes=20,max_pairs=12,prior_gap_nm=.25,match_tolerance_nm=.035,
        separation_bounds=[8,16,32],exterior_half_ns=.3,time_half_ns=1.4,
        strengths=[.25,.5,1.],exterior=EXTERIOR,arms=ARMS,
        design="External hard contact count and its EMA retained alongside the exact 20-byte specialist. "
               "Candidate pairs are outside both registered native operand sets by PDB distance. They touch "
               "boundary-group residues in the query's sequence half. Compare nearest-margin and initial "
               "soft-motion conditional lead association; use a complete equal-size opposite-half assignment "
               "for directed support, with same separation bin and 0.035 nm maximum static length gap.",
        projection="The two static registrations, original contact threshold, seed schedule, initial prefix, "
                   "risk windows and Q3 metric are unchanged. Choose from only the first 21 frames, then fix "
                   "named support throughout all trajectories. Only fitting data estimate transitions and the "
                   "separate calibration fold selects strengths. Missing supports fall back to the unchanged anchor.",
        assessment="Five original outer R1 folds, 72 fit groups, 24 calibration groups, 24 held groups. "
                   "Each role chooses a feedback gain on calibration; each policy can retain the 20-byte "
                   "anchor. Require original 5% relative gain and paired intervals vs equal-budget time "
                   "and both 20-byte specialists for further development evaluation. Preserve packing, "
                   "timing and fallback audit. No development or confirmation trajectory read.",
        controls="Same registered target as the retained boundary anchor. Native group constrained by the target "
                 "complement. External count has independent capacity and never contributes to the readout. "
                 "Time residual matches 30 dynamic bytes, half lives and roots follow previous artifacts."))


def config():
    cfg = q3.base.read(CONFIG)
    if any(DIGEST(Path(path))!=value for path,value in cfg["sources"].items()):
        raise ValueError("Q3 exterior screen provenance changed")
    return cfg


def project_case(job):
    cfg,root,case,catalog,archived = job
    tick = perf_counter()
    static,masses,residues,addresses = q3.read_reference(root,case)
    replica,stride = q3.base.kernel.geometry(root,case)
    if (case["track"],case["replica"])!=("train",1):
        raise ValueError("exterior projection must stay on canonical R1")
    native = q3.measured_centers(replica,stride,masses,residues)
    prefix = native[:cfg["observed"]]
    records = {}
    for binding in catalog["query"]:
        task = binding["task"]
        name,cutoff,edges = task["name"],task["threshold_nm"],np.asarray(task["pairs"])
        if [[addresses[i],addresses[j]] for i,j in edges]!=binding["names"]:
            raise ValueError("Q3 native mapping addresses changed")
        old = archived[name]
        terms = bind_partitions(static,edges,cutoff)["boundary"]["native"]
        near,distances = external.candidate_bank(static,prefix,edges,terms,cutoff,side=int(name[-1]),
                width=cfg["max_pairs"],prior_gap=cfg["prior_gap_nm"],tolerance=cfg["match_tolerance_nm"])
        peers = {}
        for role,pairs in near.items():
            value = np.linalg.norm(native[:,pairs[:,0]]-native[:,pairs[:,1]],axis=-1)
            peers[role] = dict(addresses=[[addresses[i],addresses[j]] for i,j in pairs],
                count=(value<cutoff).sum(-1).tolist(), reference_distances=distances[role].tolist(),capacity=len(pairs))
        if (old["edges"]!=len(edges) or old["origins"][0]!=cfg["observed"]-1
                or len(old["total"])!=len(native)):
            raise ValueError("exterior projection changed native time or capacity")
        current = np.linalg.norm(native[:,edges[:,0]]-native[:,edges[:,1]],axis=-1)<cutoff
        if (not np.array_equal(current.sum(-1),old["total"]) or
                not np.array_equal(current[:,terms].sum(-1),old["groups"]["boundary"])):
            raise ValueError("original total or boundary reference changed")
        records[name] = dict(origins=old["origins"], edges=old["edges"], selected=old["selected"],
            total=old["total"], first=old["groups"]["boundary"], peers=peers)
    if q3.base.coverage._tag(replica.path)!=case["xtc_stat"]:
        raise ValueError("Q3 native R1 trajectory changed")
    return case["cluster"],records,perf_counter()-tick


def project_rows(cfg,workers):
    _,cases,_ = fixed.registered()
    old = {c:r for fold in range(5) for c,r in READZ(local.traces_file(fold)).items()}
    catalogs = {r["system"]:r for r in READZ(fixed.CATALOG)["rows"]}
    root = q3.base.deploy.source_root()
    jobs = ((cfg,root,c,catalogs[c["system"]],old[c["cluster"]]) for c in cases)
    return q3.support.parallel(project_case,jobs,workers)


def project(workers):
    cfg = config()
    q3.committed(CONFIG)
    tick = perf_counter()
    packed = project_rows(cfg,workers)
    rows = {c:r for c,r,_ in packed}
    if len(rows)!=120 or sum(len(p["origins"]) for r in rows.values() for p in r.values())!=3360:
        raise ValueError("Q3 exterior layout coverage changed")
    q3.seal(PROJECTED,dict(config=DIGEST(CONFIG),rows=rows,wall_s=perf_counter()-tick,
                          worker_s=sum(t for *_,t in packed)))
    print("native Q3 external support", {a:sum(a in p["peers"] for r in rows.values() for p in r.values())
                                         for a in EXTERIOR},flush=True)


def trace_inputs(trace, role):
    q,a,n,m = (trace[k] for k in ("total","first","edges","selected"))
    if role=="time":
        return q,a,None,n,m
    item = trace["peers"][role]
    return list((q,a,item["count"],n,m,item["capacity"]))


def initialize(cfg, trace):
    frames = np.asarray(trace["origins"])[:,None]-np.arange(cfg["observed"]-1,-1,-1)
    return {k:trace[k] for k in ("origins","edges","selected")} | {
        **{k:np.asarray(trace[k])[frames] for k in ("total","first")},
        "peers":{k:{**p,"count":np.asarray(p["count"])[frames]} for k,p in trace["peers"].items()}}


def run_path(base, models, packet, noise, role, strength):
    """Produce aligned total, native boundary and independent exterior counts."""
    if role=="zero" and "directed" in packet["peers"]:
        return external.rollout(base,models["directed"],*trace_inputs(packet,"directed"),noise,strength=0.)
    if role in ("zero", "time") or role not in packet["peers"]:
        q,a,_ = temporal.rollout(base,models["time"],*trace_inputs(packet,"time"),noise,
                                strength=strength if role=="time" else 0.)
        return np.stack((q,a,np.zeros_like(q)),axis=-1)
    return external.rollout(base,models[role],*trace_inputs(packet,role),noise,strength=strength)


def run_fold(job):
    cfg, descriptor, archive, persist = job
    i = descriptor["index"]
    fit, tune = (set(descriptor[k]) for k in ("fit_groups","calibration_groups"))
    held = {c for c,_ in descriptor["refs"]}
    if fit&tune or (fit|tune)&held or fit|tune|held!=set(archive):
        raise ValueError("exterior Q3 folds overlap or omit native groups")
    base = READZ(Path(descriptor["model"]))["specialist"]["boundary"]
    fit_rows = [r for c in sorted(fit) for r in archive[c].values()]
    start = perf_counter()
    params = dict(recursions=cfg["recursions"],ridge=cfg["ridge"],noise_scale=descriptor["setup"][2])
    models = {"time": temporal.fit(base,[trace_inputs(r,"time") for r in fit_rows],
                                   mode="time",half=cfg["time_half_ns"],**params)}
    for role in EXTERIOR:
        data = [trace_inputs(r,role) for r in fit_rows if role in r["peers"]]
        if not data:
            raise ValueError(f"no complete training supports for {role}")
        models[role] = external.fit(base,data,half=cfg["exterior_half_ns"],**params)
    fit_s = perf_counter()-start
    start = perf_counter()
    grid = [(a,s) for a in ARMS if a!="zero" for s in cfg["strengths"]] + [("zero",0.)]
    outcomes = []
    scale = descriptor["scale"]
    for c in sorted(tune):
        for name,trace in archive[c].items():
            packet,native = initialize(cfg,trace), packed.truth(cfg,trace)
            for seed in cfg["seeds"]:
                u = packed.innovations(cfg,c,name,seed,len(native))
                scores = [packed.loss(cfg,run_path(base,models,packet,u,a,s)[...,0],native,packet["edges"],scale)
                          for a,s in grid]
                outcomes.append((c,scores))
    mean = dict(zip(grid,q3.support.equal_clusters(outcomes).mean(axis=0),strict=True))
    strengths = {a:min(cfg["strengths"],key=lambda s:mean[a,s]) if a!="zero" else 0. for a in ARMS}
    policies = {name:min(roles,key=lambda a:mean[a,strengths[a]]) for name,roles in (
        ("external_or_zero",("margin","directed","zero")),("all_or_zero",("margin","directed","time","zero")))}
    cal_s, start = perf_counter()-start,perf_counter()
    trajectories = []
    for c,name in descriptor["refs"]:
        packet = initialize(cfg,archive[c][name])
        by_seed = []
        for seed in cfg["seeds"]:
            u = packed.innovations(cfg,c,name,seed,len(packet["origins"]))
            by_seed.append([run_path(base,models,packet,u,arm,strengths[arm]) for arm in ARMS])
        trajectories.append(by_seed)
    paths = np.asarray(trajectories,dtype=np.uint16)
    entry = dict(index=i,refs=descriptor["refs"],strength=strengths,policies=policies,
        calibration=[[a,s,float(v)] for (a,s),v in mean.items()],scale=scale,baseline=descriptor["paths"])
    if not persist:
        return entry,models,paths
    path = DEST/f"paths_{i}.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream,paths=paths)
    model = DEST/f"fit_{i}.json.gz"
    q3.seal(model,models)
    return entry | dict(model=str(model),model_sha=DIGEST(model),paths=str(path),paths_sha=DIGEST(path),
        fit_s=fit_s,calibration_s=cal_s,predict_s=perf_counter()-start)


def run_folds(cfg,workers,persist):
    q3.committed(CONFIG,PROJECTED)
    manifest = READZ(PROJECTED)
    if manifest["config"]!=DIGEST(CONFIG):
        raise ValueError("exterior projection provenance mismatch")
    old = local.checked()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run_fold,((cfg,d,manifest["rows"],persist) for d in old["folds"])))


def forecast(workers):
    cfg = config()
    tick = perf_counter()
    folds = run_folds(cfg,workers,True)
    WRITE(PRED,dict(config=DIGEST(CONFIG),projection=DIGEST(PROJECTED),folds=folds,wall_s=perf_counter()-tick))
    print("sealed five Q3 exterior path folds",flush=True)


def checked():
    pred = q3.base.read(PRED)
    q3.committed(PRED,*(Path(f[k]) for f in pred["folds"] for k in ("model","paths")))
    if ((pred["config"],pred["projection"])!=(DIGEST(CONFIG),DIGEST(PROJECTED)) or
            any(DIGEST(Path(f[k]))!=f[k+"_sha"] for f in pred["folds"] for k in ("model","paths"))):
        raise ValueError("Q3 exterior forecasts changed before scoring")
    return pred


def rows_scored(cfg,pred):
    archive = READZ(PROJECTED)["rows"]
    labels = {(r["cluster"],q["task"]):dict(zip(q["starts"],q["truth"],strict=True))
              for r in READZ(q3.LABELS)["rows"] for q in r["queries"]}
    historical = {(r["cluster"],r["task"],r["seed"]):r["risk"] for r in READZ(packed.RAW)}
    result = []
    for fold in pred["folds"]:
        with np.load(fold["paths"]) as raw,np.load(fold["baseline"]) as old:
            paths = raw["paths"]
            zero = paths[:,:,ARMS.index("zero")]
            if (not np.array_equal(zero[...,0],old["total"][:,:,0,0]) or
                    not np.array_equal(zero[...,1],old["group"][:,:,0,0])):
                raise ValueError("new zero feedback failed exact compact anchor parity")
        for (c,name),packet in zip(fold["refs"],paths,strict=True):
            trace = archive[c][name]
            native = packed.truth(cfg,trace)
            edges,m = trace["edges"],trace["selected"]
            exact = np.rint(np.asarray([labels[c,name][o] for o in trace["origins"]])*edges)
            if not np.array_equal(native,exact):
                raise ValueError("exterior Q3 altered original labels")
            for seed,batch in zip(cfg["seeds"],packet,strict=True):
                risk,stat = {},{}
                zero = batch[ARMS.index("zero")]
                for arm,path in zip(ARMS,batch,strict=True):
                    q,a,b = np.moveaxis(path,-1,0)
                    validate_counts(q,a,edges,m)
                    peer = trace["peers"].get(arm)
                    if peer:
                        if np.any(b>peer["capacity"]):
                            raise ValueError("exterior contact exceeded its own capacity")
                        look = np.asarray(trace["origins"])[:,None]+np.arange(1,cfg["horizon"]+1)
                        actual = np.asarray(peer["count"])[look]/peer["capacity"]
                        stat[arm] = [float(np.mean(b)/peer["capacity"]),float(actual.mean()),
                                    float(np.mean(np.std(b/peer["capacity"],axis=-1))),
                                    float(np.mean(np.std(actual,axis=-1)))]
                    elif arm in EXTERIOR and (np.any(b) or not np.array_equal(path[...,:2],zero[...,:2])):
                        raise ValueError("unavailable exterior support did not fall back to the anchor")
                    risk[arm] = packed.loss(cfg,q,native,edges,fold["scale"])
                saved = historical.pop((c,name,seed))
                if saved["fixed_specialist"]!=risk["zero"]:
                    raise ValueError("original compact task risk changed")
                risk.update({a:saved[a] for a in REFS})
                risk.update({a:risk[role] for a,role in fold["policies"].items()})
                result.append(dict(cluster=c,task=name,seed=seed,fold=fold["index"],
                    supported=list(trace["peers"]),risk=risk,exterior=stat,windows=len(native)))
    if historical or len(result)!=720:
        raise ValueError("exterior Q3 did not retain the native denominator")
    return result


def summarize(cfg, rows):
    def combine(records):
        arms = (*ARMS,*REFS,*STRATEGIES)
        matrix = q3.support.equal_clusters((r["cluster"],[r["risk"][a] for a in arms]) for r in records)
        indices = np.random.default_rng(cfg["seed"]).integers(len(matrix),size=(cfg["bootstrap_draws"],len(matrix)))
        mean,boot = matrix.mean(0),matrix[indices].mean(1)
        paired = {}
        for i,a in enumerate(arms):
            if a in ("zero",*REFS):
                continue
            paired[a] = {b:dict(delta=float(mean[i]-mean[j]),gain=float(1-mean[i]/mean[j]),
                ci95=np.quantile(boot[:,i]-boot[:,j],[.025,.975]).tolist())
                for j,b in enumerate(arms) if b in ("time","zero","toggle_specialist","swap") and a!=b}
        return dict(means=dict(zip(arms,mean.tolist(),strict=True)),paired=paired,clusters=len(matrix),
            pairs=len(records),windows=sum(r["windows"] for r in records if r["seed"]==cfg["seeds"][0]))
    result = combine(rows)
    shared = [r for r in rows if "swap" in r["supported"]]
    result["common_support"] = combine(shared) if shared else None
    result["promote"] = [a for a in ("margin","directed",*STRATEGIES)
        if all(result["paired"][a][b]["gain"]>=cfg["minimum_relative_gain"]
               and result["paired"][a][b]["ci95"][1]<0. for b in ("time","zero","toggle_specialist"))]
    result["exterior_state"] = {a:np.mean(q3.support.equal_clusters((r["cluster"],r["exterior"][a])
                       for r in rows if a in r["exterior"]),axis=0).tolist() for a in EXTERIOR}
    return result


def score():
    cfg,pred = config(),checked()
    tick = perf_counter()
    rows = rows_scored(cfg,pred)
    q3.seal(RAW,rows)
    summary = summarize(cfg,rows)
    WRITE(SUMMARY,dict(result=summary,score_sha=DIGEST(RAW),forecast_sha=DIGEST(PRED),wall_s=perf_counter()-tick))
    print("Q3 exterior native scores",summary["means"],"promote",summary["promote"],flush=True)


def verify(workers):
    cfg,pred = config(),checked()
    saved = READZ(PROJECTED)["rows"]
    rebuilt = {c:r for c,r,_ in project_rows(cfg,workers)}
    if saved!=rebuilt:
        raise ValueError("exterior physical bindings or native count replay changed")
    n = 0
    for f,(entry,model,paths) in zip(pred["folds"],run_folds(cfg,workers,False),strict=True):
        if any(f[k]!=v for k,v in entry.items()) or READZ(Path(f["model"]))!=model:
            raise ValueError("exterior physical learning or calibration did not replay")
        with np.load(f["paths"]) as raw:
            if not np.array_equal(raw["paths"],paths):
                raise ValueError("exterior paths did not replay")
        n += paths.size
    rows = rows_scored(cfg,pred)
    if rows!=READZ(RAW) or summarize(cfg,rows)!=q3.base.read(SUMMARY)["result"]:
        raise ValueError("exterior original Q3 scores did not replay")
    WRITE(AUDIT,dict(clusters=len(saved),risk_pairs=len(rows),exact_path_components=n))
    print("Q3 exterior exact native projection and path replay",len(rows),n,flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","project","forecast","score","verify"))
    parser.add_argument("--workers",type=int,default=12)
    args=parser.parse_args()
    if args.stage in ("freeze","score"):
        {"freeze":freeze,"score":score}[args.stage]()
    else:
        {"project":project,"forecast":forecast,"verify":verify}[args.stage](args.workers)
