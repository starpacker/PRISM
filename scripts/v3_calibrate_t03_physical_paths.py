"""Calibrate T03 signed dwell on native physical paths without task labels."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from prism.v2.proposed_t03_rollout import bridge_angles
from prism.v3.angular_multistep import RescaledDeparture, occupancy_and_jumps, physics_brier
from scripts import v3_score_t03_censored_dwell as old
from scripts import v3_score_t03_dwell_reference as representation


base,matrix,parent,artifact = old.base,old.matrix,old.parent,old.artifact
readz,digest,write = old.readz,old.digest,old.write
DEST = old.DEST.with_name("atlas_v3_t03_physical_calibration_v1")
CONFIG,MODEL,FIT,CAL,CHOICE,PRED,RAW,SUMMARY,AUDIT = (DEST/n for n in (
    "config.json","base.joblib","fit.json","calibration.json.gz","selection.json","forecasts.json.gz",
    "scores.json.gz","summary.json","audit.json"))
LAYOUTS = old.LAYOUTS
ARMS = ("base","uniform","conditional")
ARCHIVED = ("dwell","signed21","ar_var")
GRID = ((1.,1.,1.),(.8,.8,1.),(.6,.6,1.),(1.25,1.25,1.),(1.,1.,2.5),(.8,.8,2.5),(.6,.6,2.5),
        (1.25,1.25,2.5),(.65,1.,1.),(1.,.65,1.),(.8,1.15,2.5),(1.15,.8,2.5),(.65,1.,2.5),(1.,.65,2.5))


def freeze():
    cfg = old.registered()
    _,roster,_ = old.previous.registered()
    groups = roster["train"]
    seq = [h for c in groups for h in c["cluster_seq_hashes"]]
    sources = [h for c in groups for h in c["cluster_pdb_sources"]]
    if len(groups)!=120 or len(seq)!=len(set(seq)) or len(sources)!=len(set(sources)):
        raise ValueError("the physical calibration requires original sequence/source-disjoint R1 groups")
    ranked = sorted((r["cluster"] for r in groups),key=lambda c:sha256(f"20261205:{c}".encode()).digest())
    cal = sorted(ranked[::5])
    fitted = sorted(set(ranked)-set(cal))
    files = (Path(__file__),Path("prism/v3/angular_multistep.py"),Path("prism/v3/angular_censor.py"),
             Path("prism/v3/angular_phase.py"),Path("prism/v3/angular_dwell.py"),Path(old.__file__),
             old.CONFIG,old.RAW,old.SUMMARY,old.previous.CONFIG,old.previous.TRAIN,old.previous.PREFIX,
             old.previous.MODEL,parent.DEST/"fit.json",representation.CONFIG,representation.RAW)
    write(CONFIG,dict(commit=artifact.support.git("rev-parse","HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files},
        fit_groups=fitted,calibration_groups=cal,rollout=cfg["rollout"],truth_sha=cfg["truth_sha"],
        equilibrium_leads=[1,5,15,30,50],jump_thresholds=[1,2,4,8],calibration_seeds=[20261205,20261206],
        grid=GRID,arms=ARMS,layout_roles=LAYOUTS,state_bytes=24,archived=ARCHIVED,
        design="Refit the signed 21-frame dwell transition, destination and emissions on 96 R1 source-disjoint "
               "groups. A separate 24 R1 source-disjoint groups choose grid factors for the departure odds. "
               "Use one core factor or factors for cores with lower-bound / known age; gap has a separate factor. "
               "All arms use the same fitted base, mapped static context, detached emissions, 21 observed samples "
               "and closed-loop physical state of angle, signed age and circular movement EMA.",
        calibration="The observed native labels for calibration are physical four-region angular occupancy and "
                    "count of physical region changes along a path, including jumps through gaps. "
                    "Average the normalized categorical Brier and the Brier over four jump-count thresholds "
                    "at five physical leads, assigning half weight to each statistic and equal cluster weight. "
                    "No first-passage task labels, named target or task-specific preference enter training/calibration.",
        evaluation="Original two layouts and same native T03 49-lead Brier, readout and risk windows across the "
                   "three exposed development protocols. Preserve legacy AR/VAR and both old and matched "
                   "representation rankings, evaluated only after path and selection seals. No confirmation split."))


def registered():
    cfg = base.read(CONFIG)
    if any(digest(Path(p))!=h for p,h in cfg["sources"].items()):
        raise ValueError("a frozen physical calibration source changed")
    return cfg


def archive(cfg):
    rows = readz(old.previous.TRAIN)["rows"]
    fit,cal = [set(cfg[k]) for k in ("fit_groups","calibration_groups")]
    if (fit&cal or (len(fit),len(cal))!=(96,24)
            or fit|cal!={r["cluster"] for r in rows} or len(rows)!=120):
        raise ValueError("physical calibration changed either of its R1 partitions")
    return {r["cluster"]:r for r in rows}


def tensors(items):
    blocks = np.concatenate([np.asarray(r["blocks"]) for r in items])
    static = np.concatenate([np.repeat(np.asarray(r["static"])[None],len(r["blocks"]),axis=0) for r in items])
    family = np.concatenate([np.full(len(r["blocks"]),r["family"],dtype=int) for r in items])
    return blocks,static,family


def fit():
    cfg = registered()
    artifact.committed(CONFIG,old.previous.TRAIN)
    items = [a for k,r in archive(cfg).items() if k in cfg["fit_groups"] for a in r["mapped"]]
    rc = cfg["rollout"]
    blocks,static,family=tensors(items)
    history,horizon = rc["history"],rc["horizon"]
    params = dict(age_cap=rc["age_cap"],decay=rc["decay"])
    state = old.memory.initialize(blocks[:,:history],signed=True,**params)
    design,legacy,before,future = [],[],[],[]
    tick=perf_counter()
    for target in blocks[:,history:].T:
        x,classic = old.memory.history_features(state,static,family,legacy_cap=rc["age_cap"])
        design.append(x)
        legacy.append(classic)
        before.append(state[:,0])
        future.append(target)
        state=old.memory.advance(state,target,**params)
    before,future = np.concatenate(before),np.concatenate(future)
    states = old.phase.physical_states(future)
    changed = old.phase.physical_states(before)!=states
    if len(changed)!=len(blocks)*horizon or len(blocks)!=96*84:
        raise ValueError("physical refit lost original R1 transitions")
    frozen = old.previous.joblib.load(old.previous.MODEL)
    with threadpool_limits(limits=4):
        hazard = HistGradientBoostingClassifier(**frozen["hazard"].get_params()).fit(np.concatenate(design),changed)
        destination = HistGradientBoostingClassifier(**frozen["destination"].get_params()).fit(
            np.concatenate(legacy)[changed],states[changed])
    if not np.array_equal(destination.classes_,np.arange(4)):
        raise ValueError("each original physical successor needs R1 coverage")
    emission = old.phase.train_emissions(np.tile(family,horizon),before,future)
    with MODEL.open("xb") as f:
        old.previous.joblib.dump(params|dict(signed=True,legacy_cap=rc["age_cap"],hazard=hazard,
                                destination=destination,emission=emission),f,compress=3)
    write(FIT,dict(config=digest(CONFIG),model=digest(MODEL),physical_blocks=len(blocks),sites=len(items),
                   transitions=len(changed),departures=int(changed.sum()),fit_clusters=len(cfg["fit_groups"]),
                   wall_s=perf_counter()-tick))


def measures(cfg,paths,last):
    return occupancy_and_jumps(paths,last,leads=cfg["equilibrium_leads"],thresholds=cfg["jump_thresholds"])


def adjusted(model,factors):
    return model if list(factors)==[1.,1.,1.] else model|dict(hazard=RescaledDeparture(model["hazard"],*factors))


def calibrate_group(job):
    cfg,model,row = job
    rc = cfg["rollout"]
    tick = perf_counter()
    data,static,family=tensors(row["mapped"])
    history,truth = np.split(data,[rc["history"]],axis=1)
    observed=measures(cfg,truth[:,None],history[:,-1])
    records=[]
    for seed in cfg["calibration_seeds"]:
        rnd=old.previous.earlier.phase_draws((row["cluster"],"physical-calibration"),seed,
                                       len(history)*rc["draws"],rc["horizon"])[0]
        draws=rnd.reshape(len(history),rc["draws"],rc["horizon"],3)
        chosen=[]
        for scale in cfg["grid"]:
            paths=old.memory.sample_paths(adjusted(model,scale),history,static,family,draws)
            occup,jumps=physics_brier(measures(cfg,paths,history[:,-1]),observed)
            by_family={n:[float(z[family==i].mean()) for z in (occup,jumps)]
                       for i,n in enumerate(old.phase.FAMILIES)}
            chosen.append(dict(occupancy=float(occup.mean()),jumps=float(jumps.mean()),by_family=by_family,
                               path_sha=sha256(paths.tobytes()).hexdigest()))
        records.append(dict(seed=seed,results=chosen))
    return dict(cluster=row["cluster"],blocks=len(data),scores=records),perf_counter()-tick


def calibration_records(cfg,workers):
    artifact.committed(FIT,MODEL)
    saved=base.read(FIT)
    if (saved["config"],saved["model"])!=(digest(CONFIG),digest(MODEL)):
        raise ValueError("physical calibration base checkpoint changed")
    model=old.previous.joblib.load(MODEL)
    rows=archive(cfg)
    tick=perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pairs=list(pool.map(calibrate_group,((cfg,model,rows[k]) for k in cfg["calibration_groups"])))
    return [r for r,_ in pairs],perf_counter()-tick,sum(s for _,s in pairs)


def choice(cfg,records):
    candidates=np.asarray([[[[v["occupancy"],v["jumps"]] for v in seed["results"]]
                             for seed in r["scores"]] for r in records])
    means=candidates.mean(axis=(0,1))
    total=means.mean(axis=1)
    uniform=min((i for i,v in enumerate(cfg["grid"]) if v[0]==v[1]),key=lambda i:total[i])
    chosen=int(total.argmin())
    return dict(choices={"base":cfg["grid"][0],"uniform":cfg["grid"][uniform],"conditional":cfg["grid"][chosen]},
                score=[dict(factors=v,occupancy=float(x[0]),jumps=float(x[1]),combined=float(y))
                       for v,x,y in zip(cfg["grid"],means,total,strict=True)])


def calibrate(workers):
    cfg=registered()
    rows,wall,worker=calibration_records(cfg,workers)
    artifact.seal(CAL,dict(config=digest(CONFIG),model=digest(MODEL),rows=rows,wall_s=wall,worker_s=worker))
    write(CHOICE,dict(config=digest(CONFIG),model=digest(MODEL),calibration=digest(CAL),**choice(cfg,rows)))


def models():
    artifact.committed(FIT,MODEL,CAL,CHOICE)
    registered_choice=base.read(CHOICE)
    if (registered_choice["config"],registered_choice["model"],registered_choice["calibration"]) != tuple(
            digest(p) for p in (CONFIG,MODEL,CAL)):
        raise ValueError("physical multi-lead calibration is not sealed")
    parent=old.previous.joblib.load(MODEL)
    return {a:adjusted(parent,registered_choice["choices"][a]) for a in ARMS}


def forecast_group(job):
    cfg,rows,kernels,bridge=job
    rc=cfg["rollout"]
    tick=perf_counter()
    pending=[(r,l,r["layouts"][l]) for r in rows for l in LAYOUTS]
    history,static,family=(np.asarray([a[k] for _,_,a in pending]) for k in ("history","static","family"))
    result={parent.key(r):dict(**{k:r[k] for k in matrix.IDENTITY},initial_basin=r["initial_basin"],
            layouts={l:{a:[] for a in ARMS} for l in LAYOUTS},native_metrics={a:[] for a in ARMS}) for r in rows}
    for seed in rc["seeds"]:
        draws=np.stack([old.previous.earlier.phase_draws((r["system"],r["replica"],r["origin"]),seed,
                                            rc["draws"],rc["horizon"])[0] for r,_,_ in pending])
        for a in ARMS:
            paths=old.memory.sample_paths(kernels[a],history,static,family,draws)
            raw_phys=measures(cfg,paths,history[:,-1])
            for i,(angles,(r,l,role)) in enumerate(zip(paths,pending,strict=True)):
                entry=result[parent.key(r)]
                physical_hash=sha256(angles.tobytes()).hexdigest()
                if role["direct"]:
                    entry["native_metrics"][a].append([z[i].tolist() for z in raw_phys])
                else:
                    indices=(np.asarray(r["bridge_u"][str(seed)])*len(bridge["residual"])).astype(int)
                    angles=bridge_angles("torsion",angles,role["reference"],r["target_reference"],bridge,indices)
                entry["layouts"][l][a].append(dict(cdf=old.previous.physical.forecast_cdf(angles,r["initial_basin"]).tolist(),
                    physical=old.previous.physical.path_summary(angles),physical_sha=physical_hash,
                    readout_sha=sha256(angles.tobytes()).hexdigest()))
    return list(result.values()),perf_counter()-tick


def replay(cfg,workers):
    artifact.committed(old.previous.PREFIX)
    kernels,bridge=models(),base.read(parent.DEST/"fit.json")["readouts"]["torsion"]
    groups=defaultdict(list)
    for row in readz(old.previous.PREFIX)["rows"]:
        groups[row["system"],row["replica"]].append(row)
    tick=perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results=list(pool.map(forecast_group,((cfg,r,kernels,bridge) for r in groups.values())))
    rows=[r for bundle,_ in results for r in bundle]
    if len(rows)!=2961 or len({parent.key(r) for r in rows})!=2961:
        raise ValueError("physical development rollout lost original risk windows")
    return rows,perf_counter()-tick,sum(s for _,s in results)


def forecast(workers):
    cfg=registered()
    rows,wall,worker=replay(cfg,workers)
    artifact.seal(PRED,dict(config=digest(CONFIG),fit=digest(FIT),choice=digest(CHOICE),rows=rows,wall_s=wall,worker_s=worker))


def checked():
    artifact.committed(PRED,CHOICE)
    raw=readz(PRED)
    if (raw["config"],raw["fit"],raw["choice"])!=tuple(digest(p) for p in (CONFIG,FIT,CHOICE)):
        raise ValueError("physical T03 predictions changed after sealing")
    return raw


def score_rows(cfg,prediction):
    if digest(old.TRUTH)!=cfg["truth_sha"]:
        raise ValueError("original T03 outcomes changed prior to scoring")
    truth={parent.key(r):r for r in readz(old.TRUTH)["rows"]}
    raw={parent.key(r):r for r in readz(old.RAW)}
    refs={parent.key(r):r for r in readz(representation.RAW)}
    prefixes={parent.key(r):r for r in readz(old.previous.PREFIX)["rows"]}
    output=[]
    for row in prediction["rows"]:
        key=parent.key(row)
        native,prior,rep,observed=truth.pop(key),raw.pop(key),refs.pop(key),prefixes.pop(key)
        onset=prior["onset"]
        if (native["initial_basin"],native["event_lead"])!=(row["initial_basin"],onset):
            raise ValueError("physical rollout and original T03 onset risk labels differ")
        direct,swap=LAYOUTS
        outcome=measures(cfg,np.asarray(native["future_rad"])[None,None], [observed["layouts"][direct]["history"][-1]])
        physical={}
        for arm,draws in row["native_metrics"].items():
            scores=[physics_brier(tuple(np.asarray(v)[None] for v in p),outcome) for p in draws]
            physical[arm]=np.asarray(scores).mean(axis=0).ravel().tolist()
        scores={l:{a:prior["scores"][l][a] for a in ARCHIVED} for l in LAYOUTS}
        for layout,arms in row["layouts"].items():
            scores[layout].update({a:old.previous.earlier.score_band_cdf(p,onset) for a,p in arms.items()})
        new_refs={h:rep["representation"][direct][h+"/state"]-rep["representation"][swap][h+"/state"]
                  for h in representation.HEADS}
        output.append(dict(**{k:row[k] for k in matrix.IDENTITY},onset=onset,scores=scores,physics=physical,
             legacy_representation=prior["representation_delta"],matched_representation=new_refs,native=prior["truth"]))
    if any((truth,raw,refs,prefixes)) or len(output)!=2961:
        raise ValueError("a registered T03 risk window was not accounted for")
    return output


def summarize(cfg,rows):
    rc=cfg["rollout"]
    settings=rc["criteria"]
    result={}
    for track,n in rc["tracks"].items():
        here=[r for r in rows if r["track"]==track]
        categories=(*ARCHIVED,*ARMS)

        def aggregate(f):
            return artifact.support.equal_clusters((r["cluster"],f(r)) for r in here)

        boot=np.random.default_rng(settings["bootstrap_seed"]).integers(n,size=(settings["bootstrap_draws"],n))

        def paired(x):
            return dict(delta=float(x.mean()),ci95=np.quantile(x[boot].mean(1),[.025,.975]).tolist())

        direct,swap=LAYOUTS
        bands=("all","early","late","prob05","prob49","core","step")
        risks={l:{a:{b:aggregate(lambda r:np.mean(r["scores"][l][a][b])) for b in bands}
                  for a in categories} for l in LAYOUTS}
        phys={a:aggregate(lambda r:r["physics"][a]) for a in ARMS}
        edges={a:risks[direct][a]["all"]-risks[swap][a]["all"] for a in categories}
        refs={"ar_var":edges["ar_var"],"representation":aggregate(lambda r:r["legacy_representation"]),
              **{h:aggregate(lambda r:r["matched_representation"][h]) for h in representation.HEADS}}
        ranks={}
        cut=settings["material_brier"]
        for arm,d in edges.items():
            ranks[arm]={}
            for name,ref in refs.items():
                relevant=abs(ref)>=cut
                distinct=relevant&(abs(d)>=cut)
                ranks[arm][name]=dict(material=int(relevant.sum()),resolved=int(distinct.sum()),
                    reversed=int((distinct&(d*ref<0)).sum()),unresolved=int((relevant&~distinct).sum()))
        result[track]=dict(windows=len(here),clusters=n,events=sum(r["onset"] is not None for r in here),
           direct={a:{b:float(z.mean()) for b,z in v.items()} for a,v in risks[direct].items()},
           swapped={a:float(z["all"].mean()) for a,z in risks[swap].items()},
           native={b:float(aggregate(lambda r:r["native"][b]).mean()) for b in ("prob49","core","step","var21")},
           phys={a:dict(occ=float(p[:,0].mean()),jumps=float(p[:,1].mean()),combined=float(p.mean()),
                        combined_minus_base=paired((p-phys["base"]).mean(1))) for a,p in phys.items()},
           contrasts={a:{b:paired(risks[direct][a][b]-risks[direct]["base"][b]) for b in bands} for a in ARMS[1:]},
           rank=ranks)
    return result


def score():
    cfg,p=registered(),checked()
    tick=perf_counter()
    raw=score_rows(cfg,p)
    artifact.seal(RAW,raw)
    write(SUMMARY,dict(tracks=summarize(cfg,raw),forecast=digest(PRED),raw=digest(RAW),wall_s=perf_counter()-tick))


def verify(workers):
    cfg,p=registered(),checked()
    artifact.committed(RAW,SUMMARY,CAL,CHOICE)
    rows,_,_=replay(cfg,workers)
    if rows!=p["rows"]:
        raise ValueError("physical calibrated development rollout did not replay")
    raw=score_rows(cfg,p)
    if raw!=readz(RAW) or summarize(cfg,raw)!=base.read(SUMMARY)["tracks"]:
        raise ValueError("physical calibration native scores changed")
    calibration,_,_=calibration_records(cfg,workers)
    old_cal=readz(CAL)
    chosen=choice(cfg,calibration)
    expected=base.read(CHOICE)
    if calibration!=old_cal["rows"] or any(expected[k]!=v for k,v in chosen.items()):
        raise ValueError("physical calibration choices or training paths did not replay")
    write(AUDIT,dict(exact=True,development_windows=len(rows),development_paths=len(rows)*len(LAYOUTS)*len(ARMS)
        *len(cfg["rollout"]["seeds"]),calibration_clusters=len(calibration),physical_opts=len(cfg["grid"])))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","fit","calibrate","forecast","score","verify"))
    parser.add_argument("--workers",type=int,default=16)
    args=parser.parse_args()
    if args.stage in ("calibrate","forecast","verify"):
        {"calibrate":calibrate,"forecast":forecast,"verify":verify}[args.stage](args.workers)
    else:
        {"freeze":freeze,"fit":fit,"score":score}[args.stage]()
