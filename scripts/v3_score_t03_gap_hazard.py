"""Refit only the gap departure component using original physical R1 data."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from prism.v3.angular_gap import GapHazard
from scripts import v3_score_t03_angular_dwell as previous


DEST=previous.DEST.with_name("atlas_v3_t03_gap_hazard_v1")
CONFIG,MODEL,FIT,PRED,RAW,SUMMARY,AUDIT=(DEST/f for f in (
    "config.json","gap.joblib","fit.json","forecasts.json.gz","scores.json.gz","summary.json","audit.json"))
DIGEST,READZ,WRITE=previous.DIGEST,previous.READZ,previous.WRITE
artifact=previous.artifact


def freeze():
    previous.registered()
    files=(previous.CONFIG,previous.TRAIN,previous.FIT,previous.MODEL,previous.PREFIX,previous.PRED,previous.RAW,
           previous.DEST/"one_step_reference_audit.json",Path(__file__),Path("prism/v3/angular_gap.py"))
    WRITE(CONFIG,dict(commit=artifact.support.git("rev-parse","HEAD"),files={
        str(p.resolve().relative_to(Path.cwd())):DIGEST(p) for p in files},
        design="From the already exposed development physical-state diagnostic, fix one failure mode: leaving a gap. "
               "Fit a binary gap exit classifier from only original R1 physical gap states. Core hazard, angular "
               "emission, destination, history size, rank criteria, random draws and scoring all remain fixed.",
        fit=dict(max_iter=40,max_leaf_nodes=12,learning_rate=.10,min_samples_leaf=24,l2_regularization=5.,
                 early_stopping=False,random_state=20261128),
        scope="Mechanism ablation on existing development tracks. Final confirmation and mixed-layout selection remain sealed."))


def registered():
    config=previous.base.read(CONFIG)
    if any(DIGEST(Path(p))!=h for p,h in config["files"].items()):
        raise ValueError("T03 gap-only experiment source changed")
    return config,previous.registered()[0]


def fit():
    cfg,protocol=registered()
    artifact.committed(CONFIG)
    archive=READZ(previous.TRAIN)
    if {r["cluster"] for r in archive["rows"]}!=set(protocol["r1_clusters"]):
        raise ValueError("gap-only fit requires only the frozen R1 groups")
    blocks=[a for r in archive["rows"] for a in r["mapped"]]
    x=np.concatenate([np.asarray(a["blocks"]) for a in blocks])
    static=np.concatenate([np.repeat(np.asarray(a["static"])[None],len(a["blocks"]),axis=0) for a in blocks])
    family=np.concatenate([np.repeat(a["family"],len(a["blocks"])) for a in blocks])
    params=dict(age_cap=protocol["age_cap"],decay=protocol["decay"])
    past=previous.dwell.initialize(x[:,:protocol["history"]],**params)
    features,changed,source=[],[],[]
    tick=perf_counter()
    for t in range(protocol["history"],x.shape[1]):
        gap=previous.phase.physical_states(past[:,0])==previous.phase.GAP
        features.append(previous.dwell.features(past[gap],static[gap],family[gap]))
        changed.append(previous.phase.physical_states(x[gap,t])!=previous.phase.GAP)
        source.append(family[gap])
        past=previous.dwell.update(past,x[:,t],**params)
    features,changed,source=np.concatenate(features),np.concatenate(changed),np.concatenate(source)
    with threadpool_limits(limits=6):
        model=HistGradientBoostingClassifier(**cfg["fit"]).fit(features,changed)
    with MODEL.open("xb") as f:
        previous.joblib.dump(model,f)
    WRITE(FIT,dict(config=DIGEST(CONFIG),model=DIGEST(MODEL),total=len(changed),departures=int(changed.sum()),
        by_family={a:dict(windows=int((source==i).sum()),departures=int(changed[source==i].sum()))
                   for i,a in enumerate(previous.phase.FAMILIES)},wall_s=perf_counter()-tick))


def expanded_model():
    parent=previous.joblib.load(previous.MODEL)
    return parent|{"hazard":GapHazard(parent["hazard"],previous.joblib.load(MODEL))}


def forecast(workers):
    _,cfg=registered()
    artifact.committed(CONFIG,FIT,MODEL)
    tick=perf_counter()
    packed=previous.forecast_groups(cfg,expanded_model(),workers)
    rows=[r for group,_,_ in packed for r in group]
    artifact.seal(PRED,dict(config=DIGEST(CONFIG),fit=DIGEST(FIT),rows=rows,wall_s=perf_counter()-tick,
                           worker_s=sum(w for _,_,w in packed)))


def compare(cfg,rows):
    result={}
    for track in cfg["tracks"]:
        selected=[r for r in rows if r["track"]==track]
        clusters=defaultdict(list)
        for r in selected:
            clusters[r["cluster"]].append(r)
        groups=list(clusters.values())
        picks=np.random.default_rng(cfg["criteria"]["bootstrap_seed"]).integers(len(groups),
                                          size=(cfg["criteria"]["bootstrap_draws"],len(groups)))

        def means(metric):
            return np.array([np.mean([metric(r) for r in group]) for group in groups])

        def interval(z):
            return dict(delta=float(z.mean()),ci95=np.quantile(z[picks].mean(1),[.025,.975]).tolist())

        target,other=previous.LAYOUTS
        before=means(lambda r:np.mean(r["before"][target]["all"]))
        after=means(lambda r:np.mean(r["after"][target]["all"]))
        err=after-means(lambda r:np.mean(r["after"][other]["all"]))
        ar=means(lambda r:r["ar_var_delta"])
        prob49=means(lambda r:np.mean(r["after"][target]["prob49"]))
        core=means(lambda r:np.mean(r["after"][target]["core"]))
        material=(abs(err)>=cfg["criteria"]["material_brier"])&(abs(ar)>=cfg["criteria"]["material_brier"])
        result[track]=dict(windows=len(selected),direct_before=float(before.mean()),direct_after=float(after.mean()),
            direct_change=interval(after-before),direct_minus_swapped=interval(err),ar_var_resolved=int(material.sum()),
            ar_var_reversed=int((material&(err*ar<0)).sum()),terminal_probability=float(prob49.mean()),
            core_transitions=float(core.mean()))
    return result


def score():
    _,cfg=registered()
    artifact.committed(PRED)
    pack=READZ(PRED)
    if (pack["config"],pack["fit"])!=(DIGEST(CONFIG),DIGEST(FIT)):
        raise ValueError("gap-only forecasts were not sealed")
    before={previous.parent.key(r):r for r in READZ(previous.RAW)}
    rows=[]
    for new in pack["rows"]:
        raw=before.pop(previous.parent.key(new))
        first,second=previous.LAYOUTS
        before_scores={a:raw["scores"][a]["dwell"] for a in previous.LAYOUTS}
        after={a:previous.earlier.score_band_cdf(new["layouts"][a]["dwell"],raw["onset"]) for a in previous.LAYOUTS}
        ar=float(np.mean(raw["scores"][first]["ar_var"]["all"])-np.mean(raw["scores"][second]["ar_var"]["all"]))
        rows.append(dict(**{k:new[k] for k in previous.matrix.IDENTITY},before=before_scores,after=after,ar_var_delta=ar))
    if before:
        raise ValueError("gap-only intervention uncovered a registered window")
    artifact.seal(RAW,rows)
    WRITE(SUMMARY,dict(prediction=DIGEST(PRED),scores=DIGEST(RAW),tracks=compare(cfg,rows)))


def verify(workers):
    _,cfg=registered()
    n=0
    old=READZ(PRED)["rows"]
    packed=previous.forecast_groups(cfg,expanded_model(),workers)
    for group,_,_ in packed:
        if group!=old[n:n+len(group)]:
            raise ValueError("gap-only frozen outputs diverged")
        n+=len(group)
    if n!=len(old) or compare(cfg,READZ(RAW))!=previous.base.read(SUMMARY)["tracks"]:
        raise ValueError("gap-only experiment no longer re-aggregates")
    WRITE(AUDIT,dict(rows=n,exact=True,path_hashes=n*len(previous.METHODS)*len(previous.LAYOUTS)*len(cfg["seeds"])))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","fit","forecast","score","verify"))
    p.add_argument("--workers",type=int,default=18)
    x=p.parse_args()
    if x.stage in ("forecast","verify"):
        {"forecast":forecast,"verify":verify}[x.stage](x.workers)
    else:
        {"freeze":freeze,"fit":fit,"score":score}[x.stage]()
