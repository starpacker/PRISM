"""Recheck T03 peer information with an explicit cross-fitted hazard channel."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

from prism.v3 import t03_peer_hazard as correction
from scripts import v3_t03_conditional_information as parent

DEST = parent.DEST.with_name("atlas_v3_t03_peer_hazard_residual_v1")
CONFIG, FIT, PRED, RAW, SUMMARY, AUDIT = (DEST / name for name in (
    "config.json","fit.json","forecasts.json.gz","scores.json.gz","summary.json","audit.json"))
digest, read, write, readz, seal = parent.digest,parent.read,parent.write,parent.readz,parent.seal
committed = parent.committed


def freeze():
    original = parent.registered()
    members = sorted(original["fit_clusters"], key=lambda s:sha256(f"20261231:{s}".encode()).digest())
    paths = (Path(__file__).resolve().relative_to(Path.cwd()),Path(correction.__file__),
             Path(parent.__file__),parent.CONFIG,parent.MODEL,parent.FIT,parent.PRED)
    write(CONFIG,dict(sources={str(p):digest(p) for p in paths},
        folds={name:i%4 for i,name in enumerate(members)},penalty=.01,
        definition="Fit four grouped cross-fits of the full-H21 static-binding hazard on the same R1 fit groups. "
                   "Fit one zero-intercept penalized correction to their out-of-fold log odds. "
                   "Only the centered physical peer, its typed interactions, initial basin and lead can change the odds. "
                   "On the unchanged held R1 groups and the three reused development tracks, use the previously sealed "
                   "96-group static head and its matching layout as an offset. Missing peers have exact target fallback. "
                   "The same correction is used for all peers. This is an exploratory follow-up to the greedy split audit."))


def registered():
    cfg = read(CONFIG)
    if any(digest(Path(p))!=h for p,h in cfg["sources"].items()):
        raise ValueError("frozen T03 mixed survival source changed")
    return cfg,parent.registered()


def offers(records, index, target, weights):
    geometry, selection, factors = [], [], []
    for i in index:
        r = records[i]
        unique = {p["program"]:p for p in r["peers"].values()}
        for p in unique.values():
            geometry.append(parent.peer_design(r,p,"dynamic"))
            selection.append(i)
            factors.append(weights[i]/len(unique))
    chosen = np.asarray(selection)
    peer = np.asarray(geometry)
    x = np.column_stack((target[chosen],peer[:,:-2],np.zeros((len(peer),2))))
    return x,peer,chosen,np.asarray(factors)


def fit():
    cfg, old = registered()
    committed(CONFIG)
    start = perf_counter()
    records = list(parent.r1_entries(old,set(cfg["folds"]),labels=True))
    target = parent.target_design(old,records)["full"]
    by_group = Counter(r["cluster"] for r in records)
    weights = np.asarray([len(records)/(len(by_group)*by_group[r["cluster"]]) for r in records])
    folds = np.asarray([cfg["folds"][r["cluster"]] for r in records])
    onset = np.asarray([r["onset"] for r in records])
    basins = np.asarray([r["basin"] for r in records])
    n = old["leads"]
    train, held = [], []
    for fold in range(4):
        x,_,idx,w = offers(records,np.flatnonzero(folds!=fold),target,weights)
        train.append((old,fold,x,onset[idx],w))
        held.append(offers(records,np.flatnonzero(folds==fold),target,weights))
    with ProcessPoolExecutor(max_workers=4) as pool:
        models = list(pool.map(parent.fit_one,train))
    parts, census = [], []
    for (index,model,stats),(x,peer,ids,w) in zip(models,held,strict=True):
        at_risk, event = parent.survival.discrete_at_risk(x,onset[ids],last_identifiable=n)
        repeats = np.minimum(onset[ids],n)
        prob = model.predict_proba(at_risk)[:,1]
        design = correction.design(np.repeat(peer,repeats,axis=0),np.repeat(basins[ids],repeats),
                                    at_risk[:,-1],n)
        parts.append((design,prob,event,np.repeat(w,repeats)))
        census.append(dict(fold=index,held_windows=len(ids),risk_rows=len(event),
                           held_clusters=len({records[i]["cluster"] for i in ids}),fitted=stats))
    values = [np.concatenate(v) for v in zip(*parts,strict=True)]
    fitted = correction.fit_offset(*values,penalty=cfg["penalty"])
    write(FIT,dict(config=digest(CONFIG),model=fitted,folds=census,wall_s=perf_counter()-start))
    print("cross-fitted T03 residual",len(values[1]),"at-risk lead rows",flush=True)


def replay(old, coefficients):
    model = joblib.load(parent.MODEL)["full/static"]
    cached = readz(parent.PRED)["rows"]
    records = list(parent.r1_entries(old,set(old["held_r1_clusters"]),labels=False))+list(parent.dev_entries(old))
    if [parent.parent.key(r) for r in records]!=[parent.parent.key(r) for r in cached]:
        raise ValueError("conditional hazard prediction roster changed")
    n = old["leads"]
    x = parent.target_design(old,records)["full"]
    forecast = [dict(**{k:r[k] for k in (*parent.matrix.KEYS,"origin","query")},cdf={}) for r in records]
    for role in parent.ROLES:
        ids = np.asarray([i for i,r in enumerate(records) if role in r["peers"]])
        peers = np.asarray([parent.peer_design(records[i],records[i]["peers"][role],"dynamic") for i in ids])
        static = np.column_stack((x[ids],peers[:,:-2],np.zeros((len(ids),2))))
        leads = np.tile(np.arange(1,n+1),len(ids))
        p = model.predict_proba(np.column_stack((np.repeat(static,n,axis=0),leads)))[:,1]
        base = parent.survival.cdf_from_hazards(p.reshape(len(ids),n))
        target = np.asarray([cached[i]["cdf"][f"full/{role}/static"] for i in ids])
        if not np.array_equal(base,target):
            raise ValueError("frozen static CDF changed during residual forecasting")
        dynamic = correction.design(np.repeat(peers,n,axis=0),
            np.repeat([records[i]["basin"] for i in ids],n),leads,n)
        adjusted = correction.apply_offset(dynamic,p,coefficients)
        combined = np.asarray([r["cdf"]["full"] for r in cached])
        combined[ids] = parent.survival.cdf_from_hazards(adjusted.reshape(len(ids),n))
        for row,cdf in zip(forecast,combined,strict=True):
            row["cdf"][role] = cdf.tolist()
    return forecast


def forecast():
    _,old = registered()
    committed(CONFIG,FIT)
    model = read(FIT)
    if model["config"]!=digest(CONFIG):
        raise ValueError("conditional residual provenance changed")
    tick = perf_counter()
    rows = replay(old,model["model"])
    seal(PRED,dict(config=digest(CONFIG),fit=digest(FIT),rows=rows,wall_s=perf_counter()-tick))
    print("sealed peer residual forecasts",len(rows),flush=True)


def score_content(old, rows):
    truth = readz(parent.RAW)
    if [parent.parent.key(r) for r in rows]!=[parent.parent.key(r) for r in truth]:
        raise ValueError("conditional residual evaluator mismatch")
    data = []
    for r,t in zip(rows,truth,strict=True):
        onset = t["onset"]
        cdf = np.asarray([r["cdf"][role] for role in parent.ROLES])
        brier = parent.matrix.metrics.scored_cdf(cdf,onset)
        nll = parent.features.onset_nll(cdf,np.full(len(cdf),onset))
        metrics = {name:{**{f"{k}/after":float(v) for k,v in zip(parent.ROLES,values,strict=True)},
                 "target":t[name]["full"],**{f"{k}/static":t[name][f"full/{k}/static"] for k in parent.ROLES}}
                   for name,values in (("brier",brier),("nll",nll))}
        data.append(dict(**{k:t[k] for k in (*parent.matrix.KEYS,"origin","query","matched","onset")},**metrics))
    result = {}
    for track in sorted({r["track"] for r in data}):
        items = [r for r in data if r["track"]==track]
        contrasts = [(f"{role}_after_minus_static",f"{role}/after",f"{role}/static",False)
            for role in ("manual","learned")]
        contrasts += [(name,f"{a.split('/')[0]}/after", b if b=="target" else f"{b.split('/')[0]}/after",strict)
                      for name,a,b,strict in parent.PRIMARY if "own_static" not in name]
        result[track] = {label:parent.comparison(old,[r for r in items if r["matched"]] if strict else items,a,b)
                         for label,a,b,strict in contrasts}
    return data,result


def checked():
    _,old = registered()
    committed(CONFIG,FIT,PRED,parent.RAW)
    stored = readz(PRED)
    if (stored["config"],stored["fit"])!=(digest(CONFIG),digest(FIT)):
        raise ValueError("peer residual seal changed")
    return old,stored


def score():
    old,stored = checked()
    rows,summary = score_content(old,stored["rows"])
    seal(RAW,rows)
    write(SUMMARY,dict(predictions=digest(PRED),raw=digest(RAW),tracks=summary))
    for track,r in summary.items():
        print(track,{key:round(v["brier"]["delta"],6) for key,v in r.items()},flush=True)


def verify():
    old,stored = checked()
    rows = replay(old,read(FIT)["model"])
    scored,summary = score_content(old,rows)
    if rows!=stored["rows"] or scored!=readz(RAW) or summary!=read(SUMMARY)["tracks"]:
        raise ValueError("explicit hazard residual replay failed")
    write(AUDIT,dict(windows=len(rows),predictions=digest(PRED),raw=digest(RAW)))
    print("exact conditional residual replay",len(rows),flush=True)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","fit","forecast","score","verify"))
    {"freeze":freeze,"fit":fit,"forecast":forecast,"score":score,"verify":verify}[parser.parse_args().stage]()
