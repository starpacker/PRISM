"""Choose T07 increment memory by task-blind native count calibration."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import ndtr

from prism.v3 import t07_count_history as history
from scripts import v3_rollout_t07_discrete as prior


origin = prior.origin
read, readz, write, seal, digest, committed = prior.read, prior.readz, prior.write, prior.seal, prior.digest, prior.committed
DEST = prior.DEST.with_name("mdcath_v3_t07_count_history_v1")
CONFIG, PRED, RAW, SUMMARY, AUDIT = (DEST/n for n in (
    "config.json", "forecasts.json.gz", "scores.json.gz", "summary.json", "audit.json"))
ARMS = ("trend", "recent", "history")
REFERENCES = ("target_age", "target_no_age", "target_variance", "historical_direct_h3")


def freeze():
    cfg = prior.registered()
    files = (Path(__file__), Path(history.__file__), prior.CONFIG, prior.PRED, prior.RAW, origin.PREFIX,
             *(origin.training_file(i) for i in range(5)))
    keys = ("sequence_folds", "temperatures", "seed", "seeds", "draws", "bootstrap_draws", "width", "horizon",
            "dt", "threshold", "dwell", "primary_interval", "brier_minimum", "recursions", "stay_pool", "destination_pool")
    write(CONFIG, dict(**{k:cfg[k] for k in keys}, commit=origin.origin.prior.git("rev-parse","HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files},
        arms=ARMS, references=REFERENCES, half_ns=cfg["half"][0], bytes=14,
        leads=[1,4,8,12,16], calibration_origins=8, calibration_seeds=[20261205,20261206],
        state="Carry three exact uint16 counts and float64 slow EMA. Add binned recent and preceding signed "
              "integer changes in successive backoff levels. Compare trend, recent and two-change history "
              "on the same training coordinate and path budget. Physical support stays in [0, region size].",
        tuning="Fit the original three complement source folds. On the fourth fit-complement fold generate "
               "at uniformly selected complete nonoverlapping windows irrespective of task eligibility. "
               "Choose depth separately per temperature by mean physical normalized-count CRPS at fixed leads. "
               "Re-fit all four complement folds once, freeze selected depth and all diagnostic candidates.",
        scoring="On the fifth fold generate the original paired 16 ns trajectories using only registered prefixes. "
                "Use terminal T07 Brier, physical count CRPS and both event stages as separate results after "
                "paths are sealed. Compare with archived exact count-age, no-age and additive variance controls "
                "and list direct H3 independently. All original 21,596 risk windows, no development or confirmation."))


def registered():
    cfg = read(CONFIG)
    if any(digest(Path(p))!=h for p,h in cfg["sources"].items()):
        raise ValueError("T07 count history dependency changed")
    return cfg


def cube(cfg, rows):
    grouped=defaultdict(list)
    for r in rows:
        for p in r["traces"]:
            grouped[f'{p["temp"]}:{p["code"]}'].append((p["total"],p["size"]))
    conversion=float(-np.expm1(-np.log(2.)*cfg["dt"]/cfg["half_ns"]))
    return {k:history.fit(v,width=cfg["width"],decay=conversion,recursions=cfg["recursions"],
                            stay=cfg["stay_pool"],destination=cfg["destination_pool"]) for k,v in grouped.items()}


def uniforms(cfg, key, count, seed):
    derived = int.from_bytes(sha256(repr((*key,seed)).encode()).digest()[:8],"big")
    samples = np.random.default_rng(derived).standard_normal((count,cfg["draws"],cfg["horizon"],2))
    return np.minimum(ndtr(samples[...,0]),np.nextafter(1.,0.))


def calibrate(cfg, models, calibration):
    fit={k:history.CountHistory(v) for k,v in models.items()}
    observed=defaultdict(list)
    counts=defaultdict(int)
    for row in calibration:
        cluster=row["cluster"]
        for q in row["traces"]:
            coords=np.asarray(q["total"],dtype=int)
            grid=np.arange(cfg["width"]-1,len(coords)-cfg["horizon"],cfg["width"]+cfg["horizon"])
            if len(grid)>cfg["calibration_origins"]:
                grid=grid[np.linspace(0,len(grid)-1,cfg["calibration_origins"],dtype=int)]
            if not len(grid):
                continue
            prefix=coords[grid[:,None]+np.arange(1-cfg["width"],1)]
            future=coords[grid[:,None]+np.arange(1,cfg["horizon"]+1)]
            key=(cluster,q["temp"],q["replica"],q["query"],"unconditional-physical-calibration")
            sampler=fit[f'{q["temp"]}:{q["code"]}']
            for seed in cfg["calibration_seeds"]:
                u=uniforms(cfg,key,len(grid),seed)
                by_arm=[history.count_crps(sampler.generate(prefix,q["size"],u,depth=a),future,q["size"],
                                           cfg["leads"]).mean(axis=0).tolist() for a in range(len(ARMS))]
                observed[q["temp"]].append((cluster,by_arm))
            counts[q["temp"]]+=len(grid)
    equal=origin.origin.prior.equal_clusters
    result={}
    for t in cfg["temperatures"]:
        data=equal(observed[t])
        avg=data.mean(axis=0)
        result[str(t)]=dict(windows=counts[t],clusters=len(data),
                            lead_crps=dict(zip(ARMS,avg.tolist(),strict=True)),
                            selected=ARMS[int(avg.mean(axis=1).argmin())])
    return result


def physical_cdf(paths,size,leads):
    samples=paths[:,:,np.asarray(leads)-1]
    indicators = samples[...,None] <= np.arange(size)[None,None,None,:]
    return indicators.mean(axis=1)


def forecast_query(cfg,sampler,row,q):
    observed=np.asarray(q["total"],dtype=int)
    key=(row["cluster"],q["temp"],q["replica"],q["query"])
    saved={a:dict(path=[],event=[],enter=[],cdf=[]) for a in ARMS}
    size=q["size"]
    for seed in cfg["seeds"]:
        u=uniforms(cfg,key,len(observed),seed)
        for i,a in enumerate(ARMS):
            path=sampler.generate(observed,size,u,depth=i)
            hit=prior.event_curve(path,size)
            mark=np.any(4*path[:,:,:cfg["horizon"]-cfg["dwell"]+1]>=size,axis=2)
            block=saved[a]
            block["path"].append(sha256(path.tobytes()).hexdigest())
            block["event"].append(hit.mean(axis=1).tolist())
            block["enter"].append(mark.mean(axis=1).tolist())
            block["cdf"].append(physical_cdf(path,size,cfg["leads"]))
    for block in saved.values():
        # The rank-score estimate averages over the original three independent seeds.
        fs=np.asarray(block["cdf"])
        block["cdf"]=fs.mean(axis=0).tolist()
        block["cdf_square"]=np.square(fs).mean(axis=0).tolist()
    return dict(key=list(key),origins=q["origins"],physical=saved)


def make_fold(job):
    cfg,held,prefix,save=job
    tick=perf_counter()
    tune=(held+1)%5
    complement={i:readz(origin.training_file(i))["rows"] for i in range(5) if i!=held}
    train=[r for f,v in complement.items() if f!=tune for r in v]
    groups={r["cluster"] for v in complement.values() for r in v}
    if len(groups)+len(prefix)!=96 or {r["cluster"] for r in prefix} & groups or any(
            cfg["sequence_folds"][r["cluster"]]!=f for f,v in complement.items() for r in v):
        raise ValueError("T07 physical model crossed its frozen source groups")
    provisional=cube(cfg,train)
    calibration=calibrate(cfg,provisional,complement[tune])
    models=cube(cfg,[r for v in complement.values() for r in v])
    fit_s=perf_counter()-tick
    samplers={k:history.CountHistory(v) for k,v in models.items()}
    rows=[forecast_query(cfg,samplers[f'{q["temp"]}:{q["code"]}'],r,q) for r in prefix
          for q in r["traces"] if q["origins"]]
    descriptor=dict(index=held,calibration=calibration,fit_groups=sorted(groups),
                    calibration_groups=sorted(r["cluster"] for r in complement[tune]))
    if not save:
        return descriptor,models,rows
    path=DEST/f"fit_{held}.json.gz"
    seal(path,dict(config=digest(CONFIG),models=models))
    return descriptor | dict(model=str(path),sha=digest(path),rows=rows,fit_calibration_s=fit_s,wall_s=perf_counter()-tick)


def folds(cfg, workers, save):
    committed(CONFIG,origin.PREFIX,*(origin.training_file(i) for i in range(5)))
    prefix=prior.split_prefix(cfg)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(make_fold,((cfg,i,v,save) for i,v in enumerate(prefix)))


def forecast(workers):
    cfg=registered()
    tick=perf_counter()
    results=list(folds(cfg,workers,True))
    seal(PRED,dict(config=digest(CONFIG),prefix=digest(origin.PREFIX),folds=results,wall_s=perf_counter()-tick))


def checked():
    p=readz(PRED)
    committed(PRED,*(Path(f["model"]) for f in p["folds"]))
    if (p["config"],p["prefix"])!=(digest(CONFIG),digest(origin.PREFIX)) or any(
            digest(Path(f["model"]))!=f["sha"] for f in p["folds"]):
        raise ValueError("T07 count-history prediction seal changed")
    return p


def score_rows(cfg,p):
    baseline={tuple(r["key"]):r for r in readz(prior.RAW)}
    prows=prior.split_prefix(cfg)
    results=[]
    for f in p["folds"]:
        archive={(r["cluster"],q["temp"],q["replica"],q["query"]):q for r in readz(origin.training_file(f["index"]))["rows"]
                 for q in r["traces"]}
        allowed={(r["cluster"],q["temp"],q["replica"],q["query"]):q for r in prows[f["index"]]
                 for q in r["traces"] if q["origins"]}
        for r in f["rows"]:
            key=tuple(r["key"])
            old=allowed.pop(key)
            if r["origins"]!=old["origins"] or key[0] in f["fit_groups"]:
                raise ValueError("T07 scored key entered a different native risk set")
            chosen=f["calibration"][str(key[1])]["selected"]
            size=old["size"]
            grid=np.asarray(r["origins"])[:,None]+np.arange(1,cfg["horizon"]+1)
            actual=np.asarray(archive[key]["total"])[grid]
            true=prior.event_curve(actual,size)
            entry=np.any(4*actual[:,:cfg["horizon"]-cfg["dwell"]+1]>=size,axis=1)
            observed=actual[:,np.asarray(cfg["leads"])-1,None]<=np.arange(size)
            risk={}
            for a,block in r["physical"].items():
                ev=np.asarray(block["event"])
                loss=np.square(ev[:,:,-1]-true[:, -1]).mean(axis=0)
                mean=[[float(z) for z in x] for x in ev.mean(axis=0)]
                # Score each empirical CDF first, then average across seeds.
                phys=np.maximum(0.,(np.asarray(block["cdf_square"])-2*np.asarray(block["cdf"])*observed+observed).mean(axis=-1))
                risk[a]=dict(loss=loss,curve=mean,enter=np.asarray(block["enter"]).mean(axis=0),crps=phys)
            for i,o in enumerate(r["origins"]):
                identity=(*key,o)
                prev=baseline.pop(identity)
                if bool(true[i,-1])!=(prev["onset"] is not None):
                    raise ValueError("T07 held trajectory event label changed")
                arm={a:dict(loss=float(v["loss"][i]),curve=v["curve"][i],enter=float(v["enter"][i]),
                            crps=v["crps"][i].tolist()) for a,v in risk.items()}
                arm["selected"]=arm[chosen]
                results.append(dict(key=list(identity),event=list(map(float,true[i])),entry=float(entry[i]),
                             arms=arm,prior={a:prev["loss"][a] for a in REFERENCES},old_curve=prev["curve"]["target_age"]))
        if allowed:
            raise ValueError("missing original T07 scoped group")
    if baseline or len(results)!=21596:
        raise ValueError("T07 count history changed evaluation coverage")
    return results


def summarize(cfg,rows):
    endpoints=(*ARMS,"selected")
    keys=(*endpoints,*REFERENCES)
    equal=origin.origin.prior.equal_clusters
    output={}
    for temp in cfg["temperatures"]:
        detail={}
        for replica in ("all",0,1):
            match=[r for r in rows if r["key"][1]==temp and (replica=="all" or r["key"][2]==replica)]
            matrix=equal((r["key"][0],[*(r["arms"][a]["loss"] for a in endpoints),
                                       *(r["prior"][a] for a in REFERENCES)]) for r in match)
            boot=np.random.default_rng(cfg["seed"]).integers(len(matrix),size=(cfg["bootstrap_draws"],len(matrix)))
            alpha=(1-cfg["primary_interval"])/2
            effects={}
            for a in endpoints:
                effects[a]={}
                for b in (*REFERENCES,"trend"):
                    diff=matrix[:,keys.index(a)]-matrix[:,keys.index(b)]
                    effects[a][b]=dict(delta=float(diff.mean()),ci=np.quantile(diff[boot].mean(axis=1),[alpha,1-alpha]).tolist())
            curve={a:equal((r["key"][0],r["arms"][a]["curve"]) for r in match).mean(axis=0).tolist() for a in endpoints}
            curve["native"]=equal((r["key"][0],r["event"]) for r in match).mean(axis=0).tolist()
            curve["target_age"]=equal((r["key"][0],r["old_curve"]) for r in match).mean(axis=0).tolist()
            entry={a:float(equal((r["key"][0],r["arms"][a]["enter"]) for r in match).mean()) for a in endpoints}
            entry["native"]=float(equal((r["key"][0],r["entry"]) for r in match).mean())
            crps={a:equal((r["key"][0],r["arms"][a]["crps"]) for r in match).mean(axis=0).tolist() for a in endpoints}
            detail[str(replica)]=dict(windows=len(match),clusters=len(matrix),brier=dict(zip(keys,matrix.mean(axis=0),strict=True)),
                    paired=effects,task_curve=curve,entry=entry,conditional={a:curve[a][-1]/weight for a,weight in entry.items()},
                    count_crps=crps)
        output[str(temp)]=detail
    return output


def score():
    cfg,p=registered(),checked()
    tick=perf_counter()
    records=score_rows(cfg,p)
    seal(RAW,records)
    write(SUMMARY,dict(forecasts=digest(PRED),raw=digest(RAW),tracks=summarize(cfg,records),wall_s=perf_counter()-tick))


def verify(workers):
    cfg,p=registered(),checked()
    committed(RAW,SUMMARY)
    count=0
    for r,probe in zip(p["folds"],folds(cfg,workers,False),strict=True):
        meta,models,rows=probe
        if any(r[k]!=v for k,v in meta.items()) or rows!=r["rows"] or models!=readz(Path(r["model"]))["models"]:
            raise ValueError("T07 conditional physical calibration or rollout did not replay")
        count+=len(rows)*len(ARMS)*len(cfg["seeds"])
    evaluated=score_rows(cfg,p)
    if evaluated!=readz(RAW) or summarize(cfg,evaluated)!=read(SUMMARY)["tracks"]:
        raise ValueError("T07 count-history Brier did not replay")
    write(AUDIT,dict(exact=True,paths=count,windows=len(evaluated),source_folds=len(p["folds"])))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","forecast","score","verify"))
    cli.add_argument("--workers",type=int,default=5)
    args=cli.parse_args()
    if args.stage in ("forecast","verify"):
        {"forecast":forecast,"verify":verify}[args.stage](args.workers)
    else:
        {"freeze":freeze,"score":score}[args.stage]()
