"""Retrospective check of whether preferred fourth states persist over time."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import v3_rollout_q3_fourth_state as trial


ROLES = trial.ROLES
REQUIRED = ("memory3", "time", "space", *ROLES)
BASELINES = ("memory3", "time", "space", "early_space", "early_any", "best_late_space", "best_late_any")
OUTPUT = trial.DEST / "local_selection.json"


def compare_fold(job):
    cfg,fold,labels,edges = job
    archive=trial.READZ(Path(fold["model"]))
    scale=archive["snapshot"]["scale"]
    rows=[]
    with np.load(fold["file"]) as data:
        for (c,t,origins),paths in zip(fold["ids"],data["counts"],strict=True):
            if len(origins)!=14 or np.any(np.diff(origins) < cfg["observed"]+cfg["horizon"]):
                raise ValueError("selection and reassessment windows must be disjoint")
            n=edges[c,t]
            y=np.rint(n*np.asarray([labels[c,t][g] for g in origins])).astype(int)
            local={}
            for name in REQUIRED:
                selected=paths[:,trial.ARMS.index(name)]
                early,late=([trial.metrics(cfg,p[sl],y[sl],n,scale)["primary"] for p in selected]
                            for sl in (slice(0,7),slice(7,14)))
                if all(x is not None for x in early+late):
                    local[name]=(float(np.mean(early)),float(np.mean(late)))
            if set(local)!=set(REQUIRED):
                rows.append(dict(cluster=c,task=t,status="incomplete_acf"))
                continue
            actions=("memory3","time",*ROLES)
            chosen={f"{phase}_{menu}":min(options,key=lambda a:local[a][slot])
                    for phase,slot in (("early",0),("best_late",1))
                    for menu,options in (("space",ROLES),("any",actions))}
            results={a:local[chosen.get(a,a)][1] for a in BASELINES}
            rows.append(dict(cluster=c,task=t,chosen=chosen,late_score=results,earliest=origins[0],
                             later_first=origins[7],status="scored"))
    return rows


def run():
    cfg,_=trial.registered()
    seal=trial.q3.base.read(trial.PRED)
    trial.q3.committed(trial.PRED,*(Path(f["file"]) for f in seal["folds"]))
    labels={(r["cluster"],q["task"]):dict(zip(q["starts"],q["truth"],strict=True))
            for r in trial.READZ(trial.q3.LABELS)["rows"] for q in r["queries"]}
    edges={(r["cluster"],q["task"]["name"]):len(q["task"]["pairs"])
           for r in trial.READZ(trial.q3.CATALOG)["rows"] for q in r["records"]}
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows=[row for group in pool.map(compare_fold,((cfg,f,labels,edges) for f in seal["folds"])) for row in group]
    values=trial.q3.support.equal_clusters((r["cluster"],[r["late_score"][a] for a in BASELINES])
                                           for r in rows if r["status"]=="scored")
    indices=np.random.default_rng(cfg["seed"]).integers(len(values),size=(cfg["bootstrap_draws"],len(values)))
    paired={}
    for i,a in enumerate(BASELINES[1:],start=1):
        delta=values[:,i]-values[:,0]
        paired[a]=dict(delta=float(delta.mean()),ci95=np.quantile(delta[indices].mean(1),[.025,.975]).tolist())
    trial.WRITE(OUTPUT,dict(analysis="Retrospective training-only check on the sealed free paths. For each query, "
        "choose an action on its first seven outcome windows and score the disjoint last seven. This consumes "
        "same-trajectory labels. The best_late arms are optimistic endpoints selected using outcomes being scored.",
        score="Original Q3 W1+ACF on each window half and seed, no changes to registered full-window scoring.",
        predictions=trial.DIGEST(trial.PRED),attempted=len(rows),
        finite=sum(r["status"]=="scored" for r in rows),clusters=len(values),
        scores=dict(zip(BASELINES,values.mean(0).tolist(),strict=True)),difference_vs_memory3=paired,rows=rows))


if __name__=="__main__":
    run()
