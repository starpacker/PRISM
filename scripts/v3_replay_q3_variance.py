"""Test the R1-selected fourth temporal state on the three frozen Q3 dev tracks."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from prism.v3.q3_fourth_state import fit_fourth, generate_fourth
from scripts import v3_rollout_q3_fourth_state as research


fixed, q3 = research.fixed,research.q3
DEST = research.DEST.with_name("atlas_v3_q3_variance_dev_v1")
CONFIG, MODEL, PRED, RAW, SUMMARY, AUDIT = (DEST/name for name in (
    "config.json","fit.json","forecast.json","scores.json.gz","summary.json","audit.json"))
DIGEST, WRITE, READZ = research.DIGEST,research.WRITE,research.READZ
NOISE = ("conditional","constant")


def freeze():
    parent,_,_=fixed.registered()
    train_only,_=research.registered()
    q3.committed(research.PRED)
    chosen=[fold["time"] for fold in q3.base.read(research.PRED)["folds"]]
    if chosen.count("variance")<3:
        raise ValueError("R1-only allocation did not select variance by majority")
    dependencies=(fixed.CONFIG,fixed.FORECAST,fixed.MODEL,fixed.TRAIN,fixed.PREFIX,fixed.OUTCOMES,fixed.SCORES,
                  research.CONFIG,research.PRED,Path(__file__),Path("prism/v3/q3_fourth_state.py"),
                  Path("prism/v3/q3_free_dynamics.py"),Path("prism/metrics.py"))
    WRITE(CONFIG,dict(commit=q3.support.git("rev-parse","HEAD"),
        files={str(p.resolve().relative_to(Path.cwd())):DIGEST(p) for p in dependencies},
        observed=parent["observed"],horizon=parent["horizon"],stride_ns=parent["stride_ns"],half=parent["half_lives"],
        draws=parent["draws"],seeds=parent["seeds"],lags=parent["lags"],ridge=parent["ridge"],
        pooling=parent["pooling"],recursions=parent["recursions"],bootstrap_draws=parent["bootstrap_draws"],
        seed=parent["seed"],medium=train_only["medium"],action="variance",selection_votes=chosen,
        state_bytes=dict(baseline=24,variance=32),score="Original 5 ns Q3 W1+ACF on the existing 111 development trajectories. "
            "Pair with exact original memory3 scores on each query and seed. Preserve edge masks, origins, physical "
            "observation, fitted scale and common random numbers. No development outcomes in fitting or role choice.",
        scope="Fixed-layout repeat on exposed development tracks. This experiment registers no spatial arm, "
              "uses no final confirmation trajectory and confers no end-to-end GO."))


def registered():
    cfg=q3.base.read(CONFIG)
    if any(DIGEST(Path(name))!=sha for name,sha in cfg["files"].items()):
        raise ValueError("Q3 variance preregistration sources changed")
    return cfg


def fit():
    cfg=registered()
    q3.committed(CONFIG)
    rows=READZ(fixed.TRAIN)["rows"]
    if len(rows)!=120 or any(row["identity"][0]!="train" or row["identity"][2]!=1 for row in rows):
        raise ValueError("variance kernel may only fit the prior 120 R1 originals")
    traces=[(np.asarray(q["counts"])/q["edges"],q["edges"],None) for row in rows for q in row["queries"]]
    started=perf_counter()
    kernel=fit_fourth(traces,cfg["action"],width=cfg["observed"],dt=cfg["stride_ns"],half=cfg["half"],
                      medium=cfg["medium"],ridge=cfg["ridge"],pooling=cfg["pooling"],recursions=cfg["recursions"])
    WRITE(MODEL,dict(config=DIGEST(CONFIG),kernel=kernel,wall_s=perf_counter()-started))


def rollout(cfg,model,row):
    by_query=[]
    for q in row["queries"]:
        prefix=np.asarray(q["counts"])/q["edges"]
        shape=len(prefix),cfg["draws"],cfg["horizon"]
        by_seed=[]
        for seed in cfg["seeds"]:
            original=np.random.default_rng(q3.paired.seed_for(*row["identity"],q["task"],seed)).standard_normal(shape)
            innovations=np.stack((original,np.zeros_like(original)),axis=-1)
            by_seed.append(np.stack([generate_fourth(model,prefix,q["edges"],innovations,conditional=n=="conditional")[0]
                                     for n in NOISE]))
        by_query.append(np.stack(by_seed))
    return np.stack(by_query)


def forecast_job(job):
    cfg,model,row=job
    started=perf_counter()
    counts=rollout(cfg,model,row)
    name="__".join(map(str,row["identity"]))+".npz"
    path=DEST/"paths"/name
    with path.open("xb") as handle:
        np.savez_compressed(handle,counts=counts)
    return dict(identity=row["identity"],file=str(path),sha256=DIGEST(path),elapsed=perf_counter()-started)


def forecast(workers):
    cfg=registered()
    q3.committed(MODEL)
    model=q3.base.read(MODEL)
    if model["config"]!=DIGEST(CONFIG):
        raise ValueError("wrong variance fit")
    rows=READZ(fixed.PREFIX)["rows"]
    (DEST/"paths").mkdir(parents=True,exist_ok=True)
    started=perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results=list(pool.map(forecast_job,((cfg,model["kernel"],row) for row in rows)))
    WRITE(PRED,dict(fit=DIGEST(MODEL),config=DIGEST(CONFIG),prefix=DIGEST(fixed.PREFIX),chunks=results,
                   workers=workers,wall_s=perf_counter()-started))


def summary(cfg, rows):
    report={}
    for track in sorted({r["track"] for r in rows}):
        result={}
        for arm in NOISE:
            bucket=[r for r in rows if (r["track"],r["noise"])==(track,arm)]
            valid=[r for r in bucket if r["variant"]["primary"] is not None and r["baseline"]["primary"] is not None]
            paired=q3.support.equal_clusters((r["cluster"],[r["variant"]["primary"],r["baseline"]["primary"]]) for r in valid)
            differences=paired[:,0]-paired[:,1]
            means=paired.mean(0)
            sample=np.random.default_rng(cfg["seed"]).integers(len(paired),size=(cfg["bootstrap_draws"],len(paired)))
            result[arm]=dict(pairs=len(bucket),valid=len(valid),clusters=len(paired),variance=float(means[0]),
                baseline=float(means[1]),delta=float(differences.mean()),relative_gain=float(1-means[0]/means[1]),
                ci95=np.quantile(differences[sample].mean(1),[.025,.975]).tolist(),
                failures=sum(r["variant"]["failed_paths"] for r in bucket))
        report[track]=result
    return report


def score():
    cfg=registered()
    prior=q3.base.read(PRED)
    q3.committed(PRED,*(Path(c["file"]) for c in prior["chunks"]))
    if (prior["fit"],prior["config"],prior["prefix"])!=(DIGEST(MODEL),DIGEST(CONFIG),DIGEST(fixed.PREFIX)):
        raise ValueError("development variance forecasts changed before scoring")
    outcomes={tuple(r["identity"]):r for r in READZ(fixed.OUTCOMES)["rows"]}
    original={(tuple(r["identity"]),r["task"],r["seed"],r["arm"]):r for r in READZ(fixed.SCORES)["rows"]
              if r["steps"]==cfg["horizon"] and r["arm"].endswith("_moments3")}
    scale=q3.base.read(fixed.MODEL)["normalization"]
    results=[]
    for item in prior["chunks"]:
        if DIGEST(Path(item["file"]))!=item["sha256"]:
            raise ValueError("archived Q3 variance forecast changed")
        key=tuple(item["identity"])
        row=outcomes[key]
        with np.load(item["file"]) as archive:
            for q,all_ in zip(row["queries"],archive["counts"],strict=True):
                y=np.asarray(q["counts"])
                for seed,paths in zip(cfg["seeds"],all_,strict=True):
                    for arm,p in zip(NOISE,paths,strict=True):
                        same=original.pop((key,q["task"],seed,f"{arm}_moments3"))
                        m=research.metrics(cfg,p,y,q["edges"],scale)
                        results.append(dict(track=key[0],system=key[1],replica=key[2],cluster=row["cluster"],task=q["task"],
                            noise=arm,seed=seed,variant=m,baseline={k:same[k] for k in m}))
    if original:
        raise ValueError("missing original Q3 baseline identity")
    q3.seal(RAW,results)
    WRITE(SUMMARY,dict(forecast=DIGEST(PRED),score=DIGEST(RAW),tracks=summary(cfg,results)))


def verify_job(job):
    cfg,model,chunk,row=job
    if DIGEST(Path(chunk["file"]))!=chunk["sha256"]:
        raise ValueError("wrong frozen variance sample")
    actual=rollout(cfg,model,row)
    with np.load(chunk["file"]) as prior:
        np.testing.assert_array_equal(actual,prior["counts"])
    return actual.size


def verify(workers):
    cfg=registered()
    raw=READZ(RAW)
    known=q3.base.read(SUMMARY)
    if known["tracks"]!=summary(cfg,raw) or known["score"]!=DIGEST(RAW) or known["forecast"]!=DIGEST(PRED):
        raise ValueError("variance published metrics do not re-aggregate")
    input_={tuple(r["identity"]):r for r in READZ(fixed.PREFIX)["rows"]}
    model=q3.base.read(MODEL)["kernel"]
    configs=[(cfg,model,c,input_[tuple(c["identity"])]) for c in q3.base.read(PRED)["chunks"]]
    started=perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        total=sum(pool.map(verify_job,configs))
    WRITE(AUDIT,dict(exact=True,trajectories=len(input_),exact_contact_counts=total,score_rows=len(raw),
                     wall_s=perf_counter()-started))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","fit","forecast","score","verify"))
    parser.add_argument("--workers",type=int,default=12)
    opts=parser.parse_args()
    if opts.stage in ("forecast","verify"):
        {"forecast":forecast,"verify":verify}[opts.stage](opts.workers)
    else:
        {"freeze":freeze,"fit":fit,"score":score}[opts.stage]()
