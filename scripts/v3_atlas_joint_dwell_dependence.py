"""Test state-conditioned physical coupling on the frozen ATLAS T03 AND task."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

from prism.v2.deployment import readout_paths
from prism.v2.operators import execute
from prism.v3 import joint_dwell_dependence as coupling
from prism.v3.angular_phase import physical_states
from prism.v3.paired_angular import shuffled_partner
from scripts import v3_atlas_joint_angular as original
from scripts import v3_calibrate_t03_physical_paths as physical
from scripts import v3_atlas_t03_layout_matrix as matrix

DEST=original.DEST.with_name("atlas_v3_joint_dwell_dependence_v1")
CONFIG,PAIRS,FIT,PRED,RAW,SUMMARY,AUDIT=(DEST/n for n in (
    "config.json","r1_pairs.json.gz","fit.json","forecasts.json.gz","scores.json.gz","summary.json","audit.json"))
read,readz,write,digest=physical.base.read,physical.readz,physical.write,physical.digest
seal,committed=physical.artifact.seal,physical.artifact.committed
dwell=physical.old.previous
MODES=("global","static","state")
PATH_ARMS=("independent",*MODES,"chosen")
ARMS=(*PATH_ARMS,"state_shuffle","state_product","chosen_shuffle","chosen_product")
BASE=MODELS=None


def freeze():
    old=original.registered()
    baseline=physical.registered()
    old_pred=original.DEST/"forecast.json.gz"
    files=(Path(__file__).resolve().relative_to(Path.cwd()),Path(coupling.__file__),
           Path(original.__file__),Path(dwell.__file__),physical.CONFIG,physical.MODEL,physical.FIT,
           dwell.TRAIN,dwell.PREFIX,original.CONFIG,old_pred,original.SITE_REGISTRY,original.audit.CONFIG)
    write(CONFIG,dict(commit=physical.artifact.support.git("rev-parse","HEAD"),
        sources={str(p):digest(p) for p in files},label_hashes=old["label_hashes"],
        fit_clusters=baseline["fit_groups"],calibration_clusters=baseline["calibration_groups"],
        random_seeds=old["random_seeds"],bootstrap_seed=old["bootstrap_seed"],draws=old["draws"],
        history=old["observed_frames"],horizon=baseline["rollout"]["horizon"],leads=49,
        permutations=8,scales=[0.,.5,1.],penalty=.005,minimum_effect=.01,bytes_per_pair=48,
        methods=MODES,arms=ARMS,
        design="Use the frozen 96-R1 signed dwell marginal kernel for both original physical sites. "
               "Change only the joint probability of simultaneous physical core/gap departure via a joint "
               "Bernoulli odds ratio. Both one-step marginal laws and conditional destinations remain exact. "
               "Compare global, static C-alpha-distance/separation and symmetric current dwell/activity features. "
               "All use two 24-byte states. Site order does not affect the law.",
        calibration="Use the original 24 calibration clusters held out of the marginal and paired fits. "
                    "Select a paired mode and scale by joint native physical next-region-change likelihood, "
                    "with independence explicitly available. No event labels or development outcomes enter selection.",
        assessment="Use all original eligible development AND windows and original 49 CDF leads. Independent "
                   "paths and physical coupled paths share innovations. For state and selected arms re-pair "
                   "B's complete path samples within initialization windows. Score eight paired permutations "
                   "separately before averaging Brier. Verify exact empirical margins; report their product "
                   "as a separate comparator. The A path must have exact parity under coupling. "
                   "All three reused development tracks are separate. Confirmation excluded."))


def config():
    cfg=read(CONFIG)
    if any(digest(Path(p))!=h for p,h in cfg["sources"].items()):
        raise ValueError("paired dwell provenance changed")
    return cfg


def static_pair(case,queries):
    ref=dwell.matrix.static_structure(case)
    tasks=dwell.matrix.tasks(queries)
    sites=[]
    for task in tasks:
        anchor=float(execute(task.observable,ref)[0])
        atoms,family,props=dwell.earlier.node_context(task.observable,ref,anchor)
        sites.append(dict(query=task.id,atoms=list(map(int,atoms)),family=int(family),static=props.tolist()))
    if len(sites)!=2:
        raise ValueError("paired dynamics requires both original sites")
    i,j=(row["atoms"][1] for row in sites)
    if ref.atom_name[i]!= "CA" or ref.atom_name[j]!="CA":
        raise ValueError("χ1 atlas site has no C-alpha geometry")
    distance=float(np.linalg.norm(ref.xyz_nm[0,i]-ref.xyz_nm[0,j]))
    separation=int(abs(ref.residue_index[i]-ref.residue_index[j]))
    return sites,[distance,separation]


def bind_r1(job):
    case,legacy=job
    tick=perf_counter()
    native=original.angular.native_queries(original.deploy.source_root(),case)
    sites,geometry=static_pair(case,native)
    reference={tuple(s["atoms"]):s for s in legacy["mapped"]}
    blocks=[]
    for s in sites:
        row=reference[tuple(s["atoms"])]
        if (s["static"],s["family"])!=(row["static"],row["family"]):
            raise ValueError("R1 pair uses a changed static layout")
        blocks.append(row["blocks"])
    if len(blocks[0])!=len(blocks[1]):
        raise ValueError("R1 pair uses a different physical grid")
    return dict(cluster=case["cluster"],system=case["system"],sites=sites,geometry=geometry,
                blocks=np.asarray(blocks).transpose(1,0,2).tolist()),perf_counter()-tick


def r1_pairs(workers):
    _,cohort,_=dwell.registered()
    recorded={r["cluster"]:r for r in readz(dwell.TRAIN)["rows"]}
    return physical.artifact.support.parallel(bind_r1,((c,recorded[c["cluster"]]) for c in cohort["train"]),workers)


def collect(workers):
    cfg=config()
    committed(CONFIG)
    tick=perf_counter()
    results=r1_pairs(workers)
    rows=[r for r,_ in results]
    if {r["cluster"] for r in rows}!=set(cfg["fit_clusters"])|set(cfg["calibration_clusters"]):
        raise ValueError("R1 physical training pairs changed")
    seal(PAIRS,dict(config=digest(CONFIG),rows=rows,wall_s=perf_counter()-tick,worker_s=sum(t for _,t in results)))
    print("sealed",len(rows),"native dual site training inputs",flush=True)


def observations(cfg,base,rows):
    arrays,statics,families,geometries,weights=[],[],[],[],[]
    for r in rows:
        sequences=np.asarray(r["blocks"])
        n=len(sequences)
        stat=np.asarray([s["static"] for s in r["sites"]])
        code=[s["family"] for s in r["sites"]]
        arrays.append(sequences)
        statics.append(np.broadcast_to(stat,(n,*stat.shape)))
        families.append(np.broadcast_to(code,(n,2)))
        geometries.append(np.broadcast_to(r["geometry"],(n,2)))
        weights.append(np.full(n,1./n))
    a,s,f,g,w=(np.concatenate(v) for v in (arrays,statics,families,geometries,weights))
    states,marginal,event=coupling.observations(base,a[:,:,:cfg["history"]],s,f,a[:,:,cfg["history"]:])
    return states,np.tile(g,(cfg["horizon"],1)),marginal,event,np.tile(w,cfg["horizon"])


def model_for(cfg):
    base=joblib.load(physical.MODEL)
    archived=readz(PAIRS)
    if archived["config"]!=digest(CONFIG):
        raise ValueError("paired training provenance changed")
    blocks={r["cluster"]:r for r in archived["rows"]}
    if set(cfg["fit_clusters"])&set(cfg["calibration_clusters"]):
        raise ValueError("paired fit and calibration overlap")
    f,c=(observations(cfg,base,[blocks[k] for k in cfg[group]]) for group in ("fit_clusters","calibration_clusters"))
    state,geo,p,y,w=f
    models={mode:coupling.fit(coupling.features(mode,state,geo),p,y,w,penalty=cfg["penalty"]) for mode in MODES}
    state,geo,p,y,w=c
    label=y[:,0].astype(int)+2*y[:,1].astype(int)
    index=np.arange(len(label))
    cal=[]
    for mode in MODES:
        pred=coupling.predict_log_odds(coupling.features(mode,state,geo),models[mode])
        for scale in cfg["scales"]:
            q=coupling.probabilities(*p.T,scale*pred)
            nll=-np.average(np.log(np.maximum(q[index,label],1e-15)),weights=w)
            both=(label==3)
            brier=np.average(np.square(q[:,3]-both),weights=w)
            cal.append(dict(mode=mode,scale=scale,nll=float(nll),both_brier=float(brier),
                            odds_percentiles=np.quantile(scale*pred,[.05,.5,.95]).tolist(),
                            mean_both=float(np.average(q[:,3],weights=w))))
    best=min(cal,key=lambda r:(r["nll"],r["scale"],MODES.index(r["mode"])))
    return dict(models=models,calibration=cal,choice={k:best[k] for k in ("mode","scale")},
                native_calibration_both=float(np.average(label==3,weights=w)),
                fit_transition_pairs=len(f[2]),calibration_transition_pairs=len(c[2]),
                native_fit_both=int(np.sum(f[3].all(1))),native_calibration_both_count=int((label==3).sum()))


def fit():
    cfg=config()
    committed(CONFIG,PAIRS)
    tick=perf_counter()
    results=model_for(cfg)
    write(FIT,dict(config=digest(CONFIG),pairs=digest(PAIRS),**results,wall_s=perf_counter()-tick))
    print("physical joint calibration selected",results["choice"],flush=True)


def dev_inputs():
    _,cohort,_=dwell.registered()
    registry={(r["track"],r["system"],r["replica"]):r["queries"]
              for r in read(original.SITE_REGISTRY)["cases"] if r["track"]!="train"}
    budget=read(original.audit.CONFIG)["layout_budget"]
    previous=readz(original.DEST/"forecast.json.gz")["rows"]
    prefix={(original.identity(r),r["query"]):r for r in readz(dwell.PREFIX)["rows"]}
    tables={}
    for case in cohort["development"]:
        key=(case["track"],case["system"],case["replica"])
        queries=registry[key]
        native=original.audit.compile_joint([original.base.rotamer_dsl(s) for s in queries],budget)
        sites,geom=static_pair(case,queries)
        tables[key]=(native,sites,geom)
    by_case=defaultdict(list)
    for row in previous:
        key=tuple(row["identity"])
        task,sites,geom=tables[key[:3]]
        if task.hash!=row["task_sha256"] or [s["query"] for s in sites]!=row["query_ids"]:
            raise ValueError("T03 AND layout changed")
        hist,basins=[],[]
        for s in sites:
            match=prefix[key,s["query"]]
            input_=match["layouts"]["direct_chi1"]
            if input_["static"]!=s["static"] or input_["support"]!=s["atoms"] or input_["family"]!=s["family"]:
                raise ValueError("dual-site static identity changed")
            hist.append(input_["history"])
            basins.append(match["initial_basin"])
        by_case[key[:3]].append((key,row["cluster"],task,sites,geom,hist,basins))
    if len(previous)!=1409 or len({tuple(r["identity"]) for r in previous})!=len(previous):
        raise ValueError("paired audit lost an original native window")
    return list(by_case.values())


def init_model():
    global BASE,MODELS
    BASE=joblib.load(physical.MODEL)
    MODELS=read(FIT)


def path_info(task,paths,basin,initial):
    info=readout_paths(task,paths,initial_core=tuple(basin))
    before=np.broadcast_to(np.asarray(initial)[:,None,None],(*paths.shape[:2],1))
    regions=physical_states(np.concatenate((before,paths),axis=-1))
    dep=regions[...,1:]!=regions[...,:-1]
    both=float(np.mean(dep[0]&dep[1]))
    return dict(cdf=info["onset_cdf"].tolist(),child=info["child_onset_cdf"].tolist(),both=both,
                departure=dep.mean(axis=(1,2)).tolist(),path_sha=sha256(paths.tobytes()).hexdigest())


def forecast_group(job):
    cfg,bundle=job
    tick=perf_counter()
    keys,clusters,tasks,sites,pairs,histories,basins=zip(*bundle,strict=True)
    h=np.asarray(histories)
    s=np.asarray([[z["static"] for z in leaf] for leaf in sites])
    f=np.asarray([[z["family"] for z in leaf] for leaf in sites])
    g=np.asarray(pairs)
    out=[dict(identity=list(k),cluster=cluster,task_sha256=task.hash,initial=initial[:,-1].tolist(),
        query_ids=[x["query"] for x in leaf],seeds=[])
        for k,cluster,task,leaf,initial in zip(keys,clusters,tasks,sites,h,strict=True)]
    choice=MODELS["choice"]
    for seed in cfg["random_seeds"]:
        rngs=[np.random.default_rng(original.seed_for(*key,seed,"signed-dual-dwell")) for key in keys]
        draws=np.stack([r.random((cfg["draws"],cfg["horizon"],2,3)) for r in rngs])
        paths={"independent":coupling.rollout(BASE,None,"global",h,s,f,g,draws,strength=0.)}
        for mode in MODES:
            paths[mode]=coupling.rollout(BASE,MODELS["models"][mode],mode,h,s,f,g,draws,strength=1.)
        scale,mode=choice["scale"],choice["mode"]
        if scale==0.:
            paths["chosen"]=paths["independent"]
        elif scale==1.:
            paths["chosen"]=paths[mode]
        else:
            paths["chosen"]=coupling.rollout(BASE,MODELS["models"][mode],mode,h,s,f,g,draws,strength=scale)
        if any(not np.array_equal(paths["independent"][:,0],p[:,0]) for p in paths.values()):
            raise ValueError("by-construction site A margin changed under coupling")
        for i,(r,task,basin,random) in enumerate(zip(out,tasks,basins,rngs,strict=True)):
            stats={a:path_info(task,np.ascontiguousarray(p[i]),basin,h[i,:,-1]) for a,p in paths.items()}
            perms=[random.permutation(cfg["draws"]) for _ in range(cfg["permutations"])]
            for a in ("state","chosen"):
                prediction=stats[a]
                controls=[path_info(task,shuffled_partner(paths[a][i],order),basin,h[i,:,-1]) for order in perms]
                if any(c["child"]!=prediction["child"] for c in controls):
                    raise ValueError("within-window re-pairing changed a native marginal CDF")
                stats[a+"_shuffle"]=dict(cdf=[v["cdf"] for v in controls],child=prediction["child"],
                                        both=[v["both"] for v in controls],path_sha=[v["path_sha"] for v in controls])
                stats[a+"_product"]=dict(cdf=np.prod(prediction["child"],axis=0).tolist(),child=prediction["child"])
            r["seeds"].append(stats)
    return out,perf_counter()-tick


def replay(cfg,workers):
    tick=perf_counter()
    with ProcessPoolExecutor(max_workers=workers,initializer=init_model) as pool:
        outputs=list(pool.map(forecast_group,((cfg,r) for r in dev_inputs())))
    return [row for rows,_ in outputs for row in rows],perf_counter()-tick,sum(t for _,t in outputs)


def forecast(workers):
    cfg=config()
    committed(FIT,PAIRS,CONFIG)
    if read(FIT)["config"]!=digest(CONFIG) or read(FIT)["pairs"]!=digest(PAIRS):
        raise ValueError("paired model fit provenance changed")
    rows,seconds,worker=replay(cfg,workers)
    seal(PRED,dict(config=digest(CONFIG),fit=digest(FIT),rows=rows,wall_s=seconds,worker_s=worker))
    print("sealed native AND signed dwell paths",len(rows),flush=True)


def checked():
    cfg=config()
    committed(CONFIG,FIT,PRED)
    p=readz(PRED)
    if (p["config"],p["fit"])!=(digest(CONFIG),digest(FIT)):
        raise ValueError("paired physical forecasts were changed after sealing")
    return cfg,p


def score_rows(cfg,prediction):
    if any(digest(Path(p))!=h for p,h in cfg["label_hashes"].items()):
        raise ValueError("original independent evaluator labels changed")
    joint={(r["track"],r["system"],r["replica"],start["origin"]):start["lead"]
           for r in readz(original.audit.LEGACY) if r["track"]!="train"
           for start in r["rows"] if start["eligible"]}
    singles={(*original.identity(r),r["query"]):r for r in readz(original.CHILD_LABELS)["rows"]}
    leads=np.arange(1,cfg["leads"]+1)
    rows=[]
    for r in prediction["rows"]:
        key=tuple(r["identity"])
        outcome=joint.pop(key)
        target=leads >= (outcome or cfg["leads"]+1)
        a,b=[singles[(*key,query)] for query in r["query_ids"]]
        edges=[v["event_lead"] or cfg["leads"]+1 for v in (a,b)]
        if max(edges)!=(outcome or cfg["leads"]+1):
            raise ValueError("compound and marginal native events disagree")
        physical_truth=np.asarray([[initial,*leaf["future_rad"]]
                                   for initial,leaf in zip(r["initial"],(a,b),strict=True)])
        native=physical_states(physical_truth)
        moves=native[:,1:]!=native[:,:-1]
        physical_native=float((moves[0]&moves[1]).mean())
        scores={}
        for arm in ARMS:
            values=[seed[arm] for seed in r["seeds"]]
            children=np.asarray([row["child"] for row in values])
            risk=float(np.mean(np.square(np.asarray([row["cdf"] for row in values])-target)))
            marginal=np.square(children-(leads[None]>=np.asarray(edges)[:,None])).mean(axis=(0,2)).tolist()
            scores[arm]=dict(brier=risk,child=marginal)
            if "both" in values[0]:
                scores[arm]["both"]=float(np.mean([row["both"] for row in values]))
        rows.append(dict(identity=list(key),cluster=r["cluster"],onset=outcome,edges=edges,
                         native_both=physical_native,scores=scores))
    if joint or len(rows)!=1409:
        raise ValueError("pair score dropped the original risk denominator")
    return rows


def summarize(cfg,rows):
    output={}
    for track in sorted({r["identity"][0] for r in rows}):
        subset=[r for r in rows if r["identity"][0]==track]
        groups=matrix.group_by_cluster(subset)
        rng=np.random.default_rng(cfg["bootstrap_seed"])
        boots=rng.integers(len(groups),size=(5000,len(groups)))
        means={a:np.array([np.mean([r["scores"][a]["brier"] for r in group]) for group in groups]) for a in ARMS}
        covariance={a:float(np.mean([np.mean([r["scores"][a]["both"] for r in group]) for group in groups]))
                    for a in ARMS if "both" in subset[0]["scores"][a]}
        covariance["native"]=float(np.mean([np.mean([r["native_both"] for r in group])
                                                       for group in groups]))
        contrasts={}
        for a in ("global","static","state","chosen"):
            opponents=("independent",a+"_shuffle",a+"_product") if a in ("state","chosen") else ("independent",)
            for b in opponents:
                contrasts[f"{a}-{b}"]=matrix.paired(means[a]-means[b],boots)
        marginal={a:np.mean([np.mean([r["scores"][a]["child"] for r in group],axis=0)
                             for group in groups],axis=0).tolist() for a in ARMS}
        output[track]=dict(windows=len(subset),clusters=len(groups),events=sum(r["onset"] is not None for r in subset),
                           brier={a:float(x.mean()) for a,x in means.items()},contrasts=contrasts,
                           marginal=marginal,simultaneous_departure=covariance)
    return output


def score():
    cfg,p=checked()
    tick=perf_counter()
    rows=score_rows(cfg,p)
    seal(RAW,rows)
    tracks=summarize(cfg,rows)
    write(SUMMARY,dict(forecast=digest(PRED),raw=digest(RAW),tracks=tracks,wall_s=perf_counter()-tick))
    for track,r in tracks.items():
        print(track,r["windows"],r["brier"],flush=True)


def verify(workers):
    cfg,p=checked()
    rows,t,_=replay(cfg,workers)
    if rows!=p["rows"]:
        raise ValueError("paired native free paths differ during replay")
    fit_test=model_for(cfg)
    fitted=read(FIT)
    if any(fitted[k]!=v for k,v in fit_test.items()):
        raise ValueError("paired physical fit or calibration changed")
    risks=score_rows(cfg,p)
    if risks!=readz(RAW) or summarize(cfg,risks)!=read(SUMMARY)["tracks"]:
        raise ValueError("paired native risks did not replay")
    hashes=len(rows)*len(cfg["random_seeds"])*(len(PATH_ARMS)+2*cfg["permutations"])
    write(AUDIT,dict(windows=len(rows),path_hashes=hashes,seconds=t,risk_sha=digest(RAW)))
    print("exact paired signed dwell parameter, path and scoring replay",len(rows),hashes,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","collect","fit","forecast","score","verify"))
    p.add_argument("--workers",type=int,default=12)
    args=p.parse_args()
    if args.stage in ("freeze","fit","score"):
        {"freeze":freeze,"fit":fit,"score":score}[args.stage]()
    else:
        {"collect":collect,"forecast":forecast,"verify":verify}[args.stage](args.workers)
