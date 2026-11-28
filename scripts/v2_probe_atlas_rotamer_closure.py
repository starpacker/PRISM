"""Test whether legal history contains predictive information beyond the current chi1 and one EMA."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import time
import tomllib
import traceback

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from prism.memory import discounted_past
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_rotamer as rot
from scripts import v2_benchmark_atlas_rotamer_context as ctx
from scripts import v2_benchmark_task_coverage as coverage

CONFIG = coverage.DEST / "atlas_t03_context_v1/config.json"
REFERENCE = ctx.PARENT / "raw.json.gz"
ARMS = ("retained", "older", "local_distance", "other_distance", "older_and_local")
CONTRASTS = (("older","retained"),("local_distance","retained"),("local_distance","other_distance"),
             ("older_and_local","older"),("older_and_local","local_distance"))
LEADS = (1,10)
DECAY = 2 ** (-.1)
HASH = coverage._digest


def views(angles, own, other):
    if angles.ndim != 2 or angles.shape[1] != 21 or own.shape != angles.shape or other.shape != angles.shape:
        raise ValueError("closure probes require a complete 21-frame legal prefix at both sites")
    if not all(np.isfinite(a).all() for a in (angles,own,other)):
        raise ValueError("nonfinite physical input to a closure probe")
    encoded = controls.encode("T02",angles)
    ema = discounted_past(encoded.swapaxes(0,1),DECAY)[-1]
    retained = np.column_stack((encoded[:,-1], ema))
    older = encoded[:,[-2,-5]].reshape(len(encoded),4)
    def packing(x):
        return np.column_stack((x[:,-1],x[:,-2],discounted_past(x.T,DECAY)[-1],x.std(axis=1)))
    local = packing(own)
    return dict(retained=retained,older=np.column_stack((retained,older)),
                local_distance=np.column_stack((retained,local)),other_distance=np.column_stack((retained,packing(other))),
                older_and_local=np.column_stack((retained,older,local)))


def registered():
    cfg=json.loads(CONFIG.read_bytes())
    files=(CONFIG, REFERENCE, ctx.PARENT/"forecast.json.gz",ctx.PARENT/"native_independent_audit.json",
           Path(__file__),Path(ctx.__file__),Path(rot.__file__),Path("prism/memory.py"))
    return dict(schema="prism-T03-conditional-mean-closure-v1", inputs={str(p):HASH(p) for p in files},
                commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                cohort=cfg["schema"], training="30 R1 clusters only, all at-risk prefixes on the original five-frame fit hop with a full 10-step reference; identical rows for all inputs",
                models="separate deterministic HGB regressions for each sine/cosine component, max_iter=100, 15 leaves, leaf size 30, ridge=1; no early stopping or development tuning",
                estimand="conditional mean of the future unit-vector embedding, squared Euclidean loss; no rollout GO from a direct probe",
                primary_lead=1, secondary_lead=10, time_grid_ns=.1, half_life_ns=1., contrasts=CONTRASTS,arms=ARMS,
                interval="5000 paired bootstrap draws, equal weights across canonical clusters, pointwise 95%",
                gate="search for missing conditional-mean information; no tolerance for a proof of equivalence is fitted")


def features(pairs,case,site):
    refs=[q["reference_nm"] for q in case["queries"]]
    angle=pairs[site,...,0]
    dist=np.log(pairs[site,...,1]/refs[site])
    other=np.log(pairs[1-site,...,1]/refs[1-site])
    basin=np.array([rot.initial_basin(v) for v in angle])
    use=np.flatnonzero([b is not None for b in basin])
    return use, views(angle[use],dist[use],other[use])


def fit(root,cases):
    parts=defaultdict(list)
    targets=defaultdict(list)
    counts=[]
    for c in cases:
        if c["track"]!="train":
            continue
        _,_,traces=ctx.extract(root,c,training=True)
        origins=np.arange(20,traces.shape[1]-max(LEADS),controls.FIT_HOP)
        pairs=traces[:,origins[:,None]+np.arange(-20,1)]
        for j,query in enumerate(c["queries"]):
            use,feat=features(pairs,c,j)
            counts.append(dict(system=c["system"],site=query["id"],windows=len(use)))
            for k,v in feat.items():
                parts[k].append(v)
            for lead in LEADS:
                targets[lead].append(controls.encode("T02",traces[j,origins[use]+lead,0]))
    models={}
    for arm in ARMS:
        x=np.concatenate(parts[arm])
        for lead in LEADS:
            y=np.concatenate(targets[lead])
            for channel in range(2):
                model=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=30,
                         l2_regularization=1.,early_stopping=False,random_state=20270105)
                models[arm,lead,channel]=model.fit(x,y[:,channel])
    return dict(models=models,counts=counts)


def forecast(root,case,models):
    origins,pairs,_=ctx.extract(root,case,training=False)
    rows=[]
    for j in range(2):
        use,feat=features(pairs,case,j)
        preds={}
        for arm in ARMS:
            preds[arm]=np.stack([np.column_stack([models[arm,lead,d].predict(feat[arm]) for d in range(2)])
                                 for lead in LEADS],axis=1)
        for i,n in enumerate(use):
            rows.append(dict(key=ctx.identity(case,j,origins[n]),cluster=case["cluster"],track=case["track"],
                        prefix_rad=pairs[j,n,:,0].tolist(),means={arm:value[i].tolist() for arm,value in preds.items()}))
    return rows


def score(root,cases,rows,state):
    src=rot.packed_read(REFERENCE)["rows"]
    key=lambda r:(r["system"],r["replica"],r["origin"],r["query"])
    actual={key(r):r for r in src}
    indexed={tuple(r["key"]):r for r in rows}
    if actual.keys()!=indexed.keys() or len(indexed)!=len(rows):
        raise ValueError("closure probes must score exactly the original at-risk population")
    raw=[]
    for k,r in indexed.items():
        theta=np.asarray(actual[k]["future_rad"])[np.array(LEADS)-1]
        y=controls.encode("T02",theta)
        scores={a:np.sum((np.asarray(p)-y)**2,axis=-1).tolist() for a,p in r["means"].items()}
        raw.append(dict(key=k,track=r["track"],cluster=r["cluster"],squared_embedding_loss=scores))
    parent={key(r):r for r in rot.packed_read(ctx.PARENT/"forecast.json.gz")["rows"]}
    if any(r["prefix_rad"]!=parent[k]["prefix"] for k,r in indexed.items()):
        raise ValueError("closure input differs from the independent reference prefix")
    summaries={}
    replay=[]
    for role in sorted({r["track"] for r in rows}):
        sample=next(c for c in cases if c["track"]==role)
        checked=forecast(root,sample,state["models"])
        if any(r!=indexed[tuple(r["key"])] for r in checked):
            raise ValueError("closure means failed independent native prefix replay")
        replay.append(dict(track=role,system=sample["system"],windows=len(checked),
                           exact_scalar_means=2*len(LEADS)*len(ARMS)*len(checked)))
        data=[r for r in raw if r["track"]==role]
        clusters=sorted({r["cluster"] for r in data})
        rng=np.random.default_rng(controls.BOOTSTRAP_SEED)
        draw=rng.integers(len(clusters),size=(5000,len(clusters)))
        by={}
        for i,lead in enumerate(LEADS):
            group={arm:np.array([np.mean([r["squared_embedding_loss"][arm][i] for r in data if r["cluster"]==c])
                                 for c in clusters]) for arm in ARMS}
            paired={}
            for a,b in CONTRASTS:
                delta=group[a]-group[b]
                paired[a+"-"+b]=dict(mean=float(delta.mean()),ci95=np.quantile(delta[draw].mean(axis=1),[.025,.975]).tolist())
            by[lead]=dict(macro={a:float(x.mean()) for a,x in group.items()},paired=paired)
        summaries[role]=dict(windows=len(data),clusters=len(clusters),leads=by)
    return raw,summaries,replay


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","fit","predict","score"))
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    d=args.out
    d.mkdir(exist_ok=True,parents=True)
    start=time.perf_counter()
    try:
        if args.stage=="freeze":
            coverage._write(d/"config.json",registered())
        else:
            c=json.loads((d/"config.json").read_bytes())
            if any(HASH(Path(p))!=h for p,h in c["inputs"].items()):
                raise ValueError("changed frozen closure registration")
            cases=json.loads(CONFIG.read_bytes())["cases"]
            root=Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
            if args.stage=="fit":
                state=fit(root,cases)
                state.update(config_sha256=HASH(d/"config.json"),fit_seconds=time.perf_counter()-start)
                ctx.publish(d/"models.joblib",lambda p:joblib.dump(state,p,compress=3))
            else:
                state=joblib.load(d/"models.joblib")
                if state["config_sha256"]!=HASH(d/"config.json"):
                    raise ValueError("closure model provenance mismatch")
                if args.stage=="predict":
                    rows=[]
                    for case in cases:
                        if case["track"]!="train":
                            rows.extend(forecast(root,case,state["models"]))
                    ctx.publish(d/"forecast.json.gz",lambda p:rot.packed_write(p,dict(rows=rows,
                          fit_sha256=HASH(d/"models.joblib"),wall_s=time.perf_counter()-start)))
                else:
                    predictions=rot.packed_read(d/"forecast.json.gz")
                    if predictions["fit_sha256"]!=HASH(d/"models.joblib"):
                        raise ValueError("unbound closure predictions")
                    raw,stats,replay=score(root,cases,predictions["rows"],state)
                    ctx.publish(d/"raw.json.gz",lambda p:rot.packed_write(p,dict(rows=raw)))
                    coverage._write(d/"summary.json",dict(scores=stats,replay=replay,fit_s=state["fit_seconds"],
                        prediction_s=predictions["wall_s"],score_replay_s=time.perf_counter()-start,
                        train_windows=sum(x["windows"] for x in state["counts"]),n_models=len(state["models"]),
                        files={p.name:HASH(p) for p in d.iterdir() if p.is_file()},failures=[]))
        print(args.stage,d,time.perf_counter()-start,flush=True)
    except Exception:
        coverage._write(d/f"{args.stage}.failure.{time.time_ns()}.json",dict(error=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
