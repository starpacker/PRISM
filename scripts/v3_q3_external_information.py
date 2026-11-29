"""Test Q3 exterior contact information with intact target history and static controls."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from prism.v3 import q3_compact_control as compact
from prism.v3 import q3_partition_memory as memory
from prism.v3.q3_contact_network import bounded_gaussian_crps
from scripts import v3_screen_q3_external_contact as screen

DEST = screen.DEST.with_name("atlas_v3_q3_external_information_v1")
CONFIG,PRED,RAW,SUMMARY,AUDIT = (DEST/n for n in ("config.json","forecasts.json.gz","scores.json.gz","summary.json","audit.json"))
q3,readz,write,digest = screen.q3,screen.READZ,screen.WRITE,screen.DIGEST
WIDTHS = ("anchor","full")
ROLES = screen.EXTERIOR
MODES = ("static","observed")
ARMS = (*WIDTHS,*(f"{w}/{r}/{m}" for w in WIDTHS for r in ROLES for m in MODES))


def freeze():
    c = screen.config()
    files = (Path(__file__).resolve().relative_to(Path.cwd()),Path(screen.__file__),screen.CONFIG,
             screen.PROJECTED,screen.local.PRED,q3.LABELS)
    write(CONFIG,dict(commit=q3.support.git("rev-parse","HEAD"),sources={str(p):digest(p) for p in files},
        **{k:c[k] for k in ("folds","observed","stride_ns","horizon","seed","bootstrap_draws","exterior_half_ns")},
        leads=[1,10,50],stride_fit=5,ridge=.01,arms=ARMS,state_bytes=dict(anchor=20,full=20+21*8,added=10),
        design="Hold the strong boundary state or that state plus all 21 target frames constant. "
               "The static and dynamic arms get the same operator, capacity and reference distance summaries. "
               "Only the observed arm also reads exterior count fraction and causal 0.3 ns EMA. "
               "Share the exact same head on original versus strict swapped geometry.",
        protocol="Five R1 groups with original three-fold fit, one-fold noise calibration and one-fold holdout. "
                 "Use matched query-weighted ridge heads of linear and additive-square features. "
                 "Fit on projected native transitions only and seal held Gaussian marginals before counting outcomes. "
                 "Use physical grids and bounded Gaussian CRPS plus Gaussian NLL. "
                 "These conditional endpoint diagnostics are supplementary to the original free path metric."))


def config():
    c = q3.base.read(CONFIG)
    if any(digest(Path(p))!=v for p,v in c["sources"].items()):
        raise ValueError("exterior information input changed")
    return c


def lagged(trace, origins, cfg):
    indices = origins[:,None]-np.arange(cfg["observed"]-1,-1,-1)
    history = np.asarray(trace["total"])[indices]
    first = np.asarray(trace["first"])[indices]
    n,m = trace["edges"],trace["selected"]
    values = memory.joint_values(history[:,-1],first[:,-1],n,m)
    _,ema = compact.initialize(history,first,n,m,cfg["stride_ns"],(.7,.3))
    state = np.column_stack((np.log1p(n)*np.ones(len(origins)),values,ema-values))
    target = {"anchor":state,"full":np.column_stack((state,history/n-values[:,:1]))}
    peer = {}
    for a,d in trace["peers"].items():
        cap = d["capacity"]
        lengths = np.asarray(d["reference_distances"])
        static = np.broadcast_to([np.log1p(cap),lengths.mean(),lengths.std()],(len(origins),3))
        x = np.asarray(d["count"])[indices]/cap
        v = x[:,0].copy()
        rate = -np.expm1(-np.log(2.)*cfg["stride_ns"]/cfg["exterior_half_ns"])
        for sample in x[:,1:].T:
            v += rate*(sample-v)
        peer[a] = {"static":np.column_stack((static,np.zeros((len(origins),2)))),
                   "observed":np.column_stack((static,x[:,-1],v-x[:,-1]))}
    return target,peer,history[:,-1]/n


def inputs(cfg,rows,ids):
    base,spatial = defaultdict(list),defaultdict(list)
    weights,peers_w,labels,peer_y=[],[],[],[]
    for c in sorted(ids):
        for name,t in sorted(rows[c].items()):
            origins = np.arange(cfg["observed"]-1,len(t["total"])-cfg["horizon"],cfg["stride_fit"])
            target, peers, q0 = lagged(t,origins,cfg)
            actual = np.asarray(t["total"])[origins[:,None]+cfg["leads"]]/t["edges"]-q0[:,None]
            labels.append(actual)
            for width,x in target.items():
                base[width].append(x)
            weights.extend(np.full(len(origins),1./(2*len(origins))))
            unique = {tuple(tuple(tuple(x) for x in e) for e in t["peers"][r]["addresses"]):r for r in peers}
            for r in unique.values():
                for width,x in target.items():
                    for mode in MODES:
                        spatial[f"{width}/{mode}"].append(np.column_stack((x,peers[r][mode])))
                peers_w.extend(np.full(len(origins),1./(2*len(origins)*len(unique))))
                peer_y.append(actual)
    common = {k:np.concatenate(v) for k,v in base.items()}
    where = {k:np.concatenate(v) for k,v in spatial.items()}
    y = np.concatenate(labels)
    z = np.concatenate(peer_y)
    w,p = np.asarray(weights),np.asarray(peers_w)
    return {**{k:(v,y,w) for k,v in common.items()},**{k:(v,z,p) for k,v in where.items()}}


def design(x,mean,std):
    z = np.clip((x-mean)/std,-6.,6.)
    return np.column_stack((np.ones(len(z)),z,z*z))


def regress(cfg,fit,cal):
    x,y,w = fit
    z,t,v=cal
    w = w/w.sum()
    center = w@x
    scale = np.maximum(np.sqrt(w@((x-center)**2)),1e-6)
    f = design(x,center,scale)
    coef = np.linalg.solve(f.T@(w[:,None]*f)+cfg["ridge"]*np.eye(f.shape[1]),f.T@(w[:,None]*y))
    error = t-design(z,center,scale)@coef
    std = np.sqrt((v/v.sum())@(error*error))
    return dict(center=center.tolist(),norm=scale.tolist(),coef=coef.tolist(),sigma=np.maximum(std,1e-6).tolist(),
                fit_count=len(x),cal_count=len(z))


def run_fold(job):
    cfg, descriptor, rows = job
    fit,tune = (set(descriptor[k]) for k in ("fit_groups","calibration_groups"))
    held = {c for c,_ in descriptor["refs"]}
    if (fit&tune or (fit|tune)&held or fit|tune|held!=set(rows)):
        raise ValueError("conditional representation groups overlap")
    a,b = (inputs(cfg,rows,ids) for ids in (fit,tune))
    models = {k:regress(cfg,v,b[k]) for k,v in a.items()}
    forecasts = []
    for c,name in descriptor["refs"]:
        t = rows[c][name]
        target,peer,q0 = lagged(t,np.asarray(t["origins"]),cfg)
        centers,spread = {},{}
        for key in ARMS:
            tokens=key.split("/")
            width=tokens[0]
            x=target[width]
            model=models[width]
            if len(tokens)==3 and tokens[1] in peer:
                _,role,mode=tokens
                x=np.column_stack((x,peer[role][mode]))
                model=models[f"{width}/{mode}"]
            centers[key]=np.clip(q0[:,None]+design(x,model["center"],model["norm"])@model["coef"],0.,1.).tolist()
            spread[key]=model["sigma"]
        forecasts.append(dict(cluster=c,task=name,origins=t["origins"],edges=t["edges"],
                              matched="swap" in peer,means=centers,scale=spread))
    return dict(index=descriptor["index"],models=models,rows=forecasts)


def replay(cfg,workers):
    q3.committed(CONFIG,screen.PROJECTED)
    rows = readz(screen.PROJECTED)["rows"]
    prior = screen.local.checked()["folds"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run_fold,((cfg,f,rows) for f in prior)))


def forecast(workers):
    cfg=config()
    tick=perf_counter()
    folds=replay(cfg,workers)
    q3.seal(PRED,dict(config=digest(CONFIG),folds=folds,wall_s=perf_counter()-tick))


def outcomes(cfg,folds):
    labels={(r["cluster"],q["task"]):dict(zip(q["starts"],q["truth"],strict=True))
            for r in readz(q3.LABELS)["rows"] for q in r["queries"]}
    result=[]
    for f in folds:
        for r in f["rows"]:
            truth=np.asarray([labels[r["cluster"],r["task"]][i] for i in r["origins"]])[:,np.asarray(cfg["leads"])-1]
            score={}
            for a in ARMS:
                v=np.asarray(r["means"][a])
                s=np.maximum(np.asarray(r["scale"][a]),.5/r["edges"])
                loss=bounded_gaussian_crps(v,s,truth)
                nll=np.log(s)+.5*((truth-v)/s)**2+.5*np.log(2*np.pi)
                score[a]=np.column_stack((loss.mean(0),nll.mean(0))).tolist()
            result.append(dict(cluster=r["cluster"],task=r["task"],windows=len(truth),matched=r["matched"],score=score))
    if len(result)!=240 or sum(r["windows"] for r in result)!=3360:
        raise ValueError("Q3 exterior information did not cover original risk windows")
    return result


def summary(cfg, rows):
    result={}
    for width in WIDTHS:
        for (label,a,b,matched) in (
            ("nearest_observed","margin/observed","margin/static",False),
            ("directed_observed","directed/observed","directed/static",False),
            ("directed_minus_swap","directed/observed","swap/observed",True),
            ("directed_minus_target","directed/observed",None,False)):
            a=f"{width}/{a}"
            b=width if b is None else f"{width}/{b}"
            groups=q3.support.equal_clusters((r["cluster"],np.asarray(r["score"][a])-r["score"][b])
                       for r in rows if not matched or r["matched"])
            boot=np.random.default_rng(cfg["seed"]).integers(len(groups),size=(cfg["bootstrap_draws"],len(groups)))
            alpha=.05/(2*len(cfg["leads"]))
            result[f"{width}/{label}"]=dict(delta=groups.mean(0).tolist(),clusters=len(groups),
                 interval=np.quantile(groups[boot].mean(1),[alpha,1-alpha],axis=0).tolist())
    return result


def checked():
    cfg=config()
    q3.committed(PRED)
    p=readz(PRED)
    if p["config"]!=digest(CONFIG):
        raise ValueError("sealed exterior information CDF changed")
    return cfg,p


def score():
    cfg,p=checked()
    rows=outcomes(cfg,p["folds"])
    q3.seal(RAW,rows)
    write(SUMMARY,dict(comparisons=summary(cfg,rows),predictions=digest(PRED),raw=digest(RAW)))


def verify(workers):
    cfg,p=checked()
    folds=replay(cfg,workers)
    rows=outcomes(cfg,folds)
    if folds!=p["folds"] or rows!=readz(RAW) or summary(cfg,rows)!=q3.base.read(SUMMARY)["comparisons"]:
        raise ValueError("exterior information prediction or exact score replay changed")
    write(AUDIT,dict(queries=len(rows),windows=sum(r["windows"] for r in rows),values=3360*len(ARMS)*len(cfg["leads"])))
    print("Q3 exterior conditional risks and forecasts replay 3360 windows",flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","forecast","score","verify"))
    parser.add_argument("--workers",type=int,default=5)
    args=parser.parse_args()
    if args.stage in ("freeze","score"):
        {"freeze":freeze,"score":score}[args.stage]()
    else:
        {"forecast":forecast,"verify":verify}[args.stage](args.workers)
