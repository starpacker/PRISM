"""Use a strict static distance tolerance for a T07 support-replacement diagnostic."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import h5py
import joblib
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingClassifier

from scripts import v3_screen_t07_distance_transfer as transfer


prior, base, geo = transfer.prior, transfer.base, transfer.geometry
READ, READZ, WRITE, SEAL, DIGEST, COMMITTED = transfer.READ, transfer.READZ, transfer.WRITE, transfer.SEAL, transfer.DIGEST, transfer.COMMITTED
DEST = transfer.DEST.with_name("mdcath_v3_t07_matched_distance_v1")
CONFIG, PREFIX, PRED, RAW, SUMMARY, AUDIT = (DEST/n for n in (
    "config.json", "prefixes.json.gz", "forecasts.json.gz", "scores.json.gz", "summary.json", "audit.json"))
TOLERANCE = .05
FITS = ("target", "main", "swap")
ARMS = (*FITS, "fixed_swap", "h3")


def match(reference, atom_map, chains, region, primary, tolerance):
    """Find a complete equal-capacity matching without reusing any primary pair."""
    n = len(atom_map)
    has_o = np.asarray(["C" in a and "O" in a for a in atom_map])
    has_n = np.asarray(["N" in a and "H" in a for a in atom_map])
    members = np.isin(np.arange(n), region)
    same = np.asarray(chains)[:,None] == np.asarray(chains)[None,:]
    legal = has_o[:,None] & has_n[None,:] & (members[:,None] | members[None,:])
    legal &= ~same | (abs(np.arange(n)[:,None]-np.arange(n)[None,:]) >= 3)
    used = {tuple(p) for p in primary}
    candidates = [(atom_map[i]["C"],atom_map[i]["O"],atom_map[j]["N"],atom_map[j]["H"])
                  for i,j in zip(*np.nonzero(legal),strict=True)]
    candidates = np.asarray([p for p in candidates if p not in used],dtype=int)
    if len(candidates) < len(primary):
        return None,None
    primary = np.asarray(primary)
    def length(p):
        return np.linalg.norm(reference[p[:,1]]-reference[p[:,2]],axis=1)

    error = abs(length(primary)[:,None] - length(candidates)[None,:])
    i,j = linear_sum_assignment(np.where(error <= tolerance, error, 1e6))
    selected = error[i,j]
    return (candidates[j],selected) if np.all(selected <= tolerance) else (None,None)


def freeze():
    cfg,_ = transfer.config()
    files = (Path(__file__), transfer.CONFIG, transfer.PRED, transfer.SUMMARY, prior.PREFIX)
    fields = ("sequence_folds", "temperatures", "seed", "bootstrap_draws", "primary_interval", "hgb", "brier_minimum")
    WRITE(CONFIG,dict(**{k:cfg[k] for k in fields},sources={str(p):DIGEST(p) for p in files},
        commit=base.prior.git("rev-parse","HEAD"), tolerance_nm=TOLERANCE,
        method="Use only the original static structure and named region. In a distance-only comparison, let the "
               "new support change the query-side atom too, retain at least one query endpoint per pair, and "
               "forbid the original C/O/N/H combinations. Require each new O–N length within .05 nm (approximately "
               "one soft-contact smoothing range) of its assigned original pair. No outcome-based matching.",
        contrast="Conduct the comparison on the identical valid query/window support in each fold. Refit main, "
                 "strict swap, and target-only with the same static context and cases. All dynamic arms fall "
                 "back to the archived pooled H3 on unavailable queries. Also apply fixed-weight swap. "
                 "Keep the complete original T07 risk denominator. This is a post-observation control on R1."))


def config():
    cfg=READ(CONFIG)
    if any(DIGEST(Path(p))!=sha for p,sha in cfg["sources"].items()):
        raise ValueError("strict distance-matching freeze changed")
    _,cases=transfer.config()
    return cfg,cases


def measure_case(job):
    cfg,case,existing=job
    tick=perf_counter()
    path=base.root()/case["file"]
    if base.t07._tag(path)!=case["file_stat"]:
        raise ValueError("strict match native source changed")
    bindings,out={},[]
    with h5py.File(path,"r") as f:
        domain=base.md_group(f)
        ref,atoms,chains,keys,names=prior.atom_addresses(domain,case)
        bound={}
        for q in (q for q in case["queries"] if not q["heldout_query"]):
            tag=q["query"]
            first=transfer.rebind(existing["programs"][tag]["physical"]["main"],keys,names)
            alt,gap=match(ref,atoms,chains,q["residues"],first,cfg["tolerance_nm"])
            if alt is None:
                bindings[tag]=None
            else:
                bound[tag]=alt
                bindings[tag]=dict(pairs=[[[list(keys[i]),names[i]] for i in p] for p in alt],error_nm=gap.tolist())
        for temp in cfg["temperatures"]:
            for replica in case["replicas"]:
                rows=[q for q in existing["traces"] if (q["temp"],q["replica"])==(temp,replica) and q["query"] in bound]
                if not rows:
                    continue
                grids=[np.asarray(r["origins"],dtype=int)[:,None]-np.arange(2,-1,-1) for r in rows]
                frames=np.unique(np.concatenate(grids))
                coord=np.asarray(domain[str(temp)][str(replica)]["coords"][frames],dtype=float)/10.
                for q,g in zip(rows,grids,strict=True):
                    d=geo.measure(coord,bound[q["query"]])[0][np.searchsorted(frames,g)]
                    out.append(dict(query=q["query"],temp=temp,replica=replica,origins=q["origins"],
                                    value=np.column_stack((d[:,-1],d[:,-1]-d[:,-2])).tolist()))
    if base.t07._tag(path)!=case["file_stat"]:
        raise ValueError("strict match source changed while projecting")
    return dict(cluster=case["cluster"],bindings=bindings,rows=out,worker_s=perf_counter()-tick)


def project(workers):
    cfg,cases=config()
    COMMITTED(CONFIG)
    old={r["cluster"]:r for r in READZ(prior.PREFIX)["records"]}
    tick=perf_counter()
    results=base.prior.parallel(measure_case,((cfg,c,old[c["cluster"]]) for c in cases),workers)
    SEAL(PREFIX,dict(config=DIGEST(CONFIG),records=results,wall_s=perf_counter()-tick))


def tables(cfg):
    COMMITTED(PREFIX)
    p=READZ(PREFIX)
    if p["config"]!=DIGEST(CONFIG):
        raise ValueError("strict match prefix seal changed")
    data={(r["cluster"],q["temp"],q["replica"],q["query"],o):v for r in p["records"] for q in r["rows"]
           for o,v in zip(q["origins"],q["value"],strict=True)}
    original=transfer.inputs()
    fallback={tuple(k):v for r in transfer.sealed()["folds"] if r["replica"] is None
              for k,v in zip(r["keys"],r["p"]["plain"],strict=True)}
    units={}
    for t,(ids,x) in original.items():
        available=np.asarray([k in data for k in ids])
        alt=np.asarray([data.pop(k,[0.,0.]) for k in ids])
        units[t]=(ids,available,np.array([fallback.pop(k) for k in ids]),
                  dict(target=x["target_derived"],main=x["distance"],
                       swap=np.column_stack((x["distance"][:,:-2],alt))))
    if data or fallback:
        raise ValueError("unpaired strict T07 distance data")
    return units


def forecast_models(models,x,ix,availability,h3):
    predictions={a:m.predict_proba(x[a][ix])[:,1] for a,m in models.items()}
    predictions["fixed_swap"]=models["main"].predict_proba(x["swap"][ix])[:,1]
    return {a:np.where(availability[ix],v,h3[ix]).tolist() for a,v in predictions.items()} | {"h3":h3[ix].tolist()}


def fit_job(job):
    cfg,t,fold,data,truth=job
    ids,available,h3,x=data
    train,held=transfer.membership(ids,cfg["sequence_folds"],fold)
    train=train[available[train]]
    y=[truth[ids[i]] is not None for i in train]
    models={a:HistGradientBoostingClassifier(**cfg["hgb"]).fit(x[a][train],y) for a in FITS}
    path=DEST/f"fit_{t}_{fold}.joblib"
    with path.open("xb") as stream:
        joblib.dump(models,stream,compress=3)
    return dict(temp=t,fold=fold,keys=[ids[i] for i in held],p=forecast_models(models,x,held,available,h3),
                success=available[held].tolist(),fit_windows=len(train),fit_groups=sorted({ids[i][0] for i in train}),
                path=str(path),sha=DIGEST(path))


def forecast(workers):
    cfg,_=config()
    inputs=tables(cfg)
    known=base.locked_label_index()
    tick=perf_counter()
    jobs=((cfg,t,i,d,{k:known[k] for k in d[0] if cfg["sequence_folds"][k[0]]!=i})
          for t,d in inputs.items() for i in range(5))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        folds=list(pool.map(fit_job,jobs))
    SEAL(PRED,dict(config=DIGEST(CONFIG),prefix=DIGEST(PREFIX),folds=folds,wall_s=perf_counter()-tick))


def sealed():
    p=READZ(PRED)
    COMMITTED(PRED,*(Path(f["path"]) for f in p["folds"]))
    if (p["config"],p["prefix"])!=(DIGEST(CONFIG),DIGEST(PREFIX)) or any(
            DIGEST(Path(f["path"]))!=f["sha"] for f in p["folds"]):
        raise ValueError("strict distance forecast seal changed")
    return p


def score_rows(p):
    labels=base.locked_label_index()
    rows=[]
    for b in p["folds"]:
        for i,key in enumerate(b["keys"]):
            event=labels.pop(tuple(key)) is not None
            if key[0] in b["fit_groups"]:
                raise ValueError("strict T07 held group included in fitting")
            rows.append(dict(key=key,available=b["success"][i],event=event,
                             brier={a:(v[i]-event)**2 for a,v in b["p"].items()}))
    if labels or len(rows)!=21596:
        raise ValueError("strict distance matching changed original risk windows")
    return rows


def summarize(cfg,rows):
    out={}
    for t in cfg["temperatures"]:
        out[str(t)]={}
        for name in ("all","matched"):
            use=[r for r in rows if r["key"][1]==t and (name=="all" or r["available"])]
            matrix=base.prior.equal_clusters((r["key"][0],[r["brier"][a] for a in ARMS]) for r in use)
            bootstrap=np.random.default_rng(cfg["seed"]).integers(len(matrix),size=(cfg["bootstrap_draws"],len(matrix)))
            alpha=(1-cfg["primary_interval"])/2
            gain={}
            for a in ("target","swap","fixed_swap","h3"):
                d=matrix[:,ARMS.index("main")]-matrix[:,ARMS.index(a)]
                gain[a]=[float(d.mean()),*np.quantile(d[bootstrap].mean(axis=1),[alpha,1-alpha]).tolist()]
            out[str(t)][name]=dict(windows=len(use),clusters=len(matrix),available=sum(r["available"] for r in use),
                                   mean=dict(zip(ARMS,matrix.mean(axis=0),strict=True)),main_minus=gain)
    return out


def score():
    cfg,_=config()
    rows=score_rows(sealed())
    SEAL(RAW,rows)
    WRITE(SUMMARY,dict(predictions=DIGEST(PRED),scores=DIGEST(RAW),tracks=summarize(cfg,rows)))


def verify():
    cfg,_=config()
    COMMITTED(RAW,SUMMARY)
    p=sealed()
    inputs=tables(cfg)
    n=0
    for b in p["folds"]:
        ids,available,h3,x=inputs[b["temp"]]
        _,held=transfer.membership(ids,cfg["sequence_folds"],b["fold"])
        if [list(ids[i]) for i in held]!=b["keys"] or forecast_models(
                joblib.load(b["path"]),x,held,available,h3)!=b["p"]:
            raise ValueError("strict T07 distance forecasts did not replay")
        n+=len(held)*len(ARMS)
    rows=score_rows(p)
    if rows!=READZ(RAW) or summarize(cfg,rows)!=READ(SUMMARY)["tracks"]:
        raise ValueError("strict match native score replay failed")
    WRITE(AUDIT,dict(exact=True,windows=len(rows),probabilities=n,folds=len(p["folds"])))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","project","forecast","score","verify"))
    cli.add_argument("--workers",type=int,default=16)
    args=cli.parse_args()
    if args.stage in ("project","forecast"):
        {"project":project,"forecast":forecast}[args.stage](args.workers)
    else:
        {"freeze":freeze,"score":score,"verify":verify}[args.stage]()
