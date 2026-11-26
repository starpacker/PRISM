"""Pair projection comparisons across seeds and resample by held-out protein."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from prism.instability_data import TASKS
from scripts.analyze_mdcath_instability import paired
from scripts.audit_data import dump
from scripts.train_projection_exploration import ARMS, PREDICTIVE_ARMS, experiment


def selection_metrics(rows):
    by_case = defaultdict(dict)
    for r in rows:
        by_case[r["model"],r["system"],r["T"]][r["task"]]=np.asarray(r["weights"])
    history = defaultdict(list)
    for (model,_,_),tasks in by_case.items():
        for task,p in tasks.items():
            q = tasks["instability"]
            best=p.argmax(0)
            normal=p/np.linalg.norm(p,axis=0)
            cosine=(normal.T@normal)[np.triu_indices(len(best),1)].mean()
            history[model].append({
                "task":task,
                "overlap":float(cosine),
                "distinct_top_groups":int(len(set(best))),
                "effective_groups_per_slot":float(np.exp(-(p*np.log(np.maximum(p,1e-30))).sum(0)).mean()),
                "tv_vs_instability":float(abs(p-q).sum(0).mean()/2),
                "switched_vs_instability":float((best!=q.argmax(0)).mean()),
            })
    report={}
    for model,values in history.items():
        report[model]={}
        for task in TASKS:
            group=[v for v in values if v["task"]==task]
            report[model][task]={k:float(np.mean([g[k] for g in group])) for k in group[0] if k!="task"}
    return report


def scores(rows,seeds,arms):
    outcomes, failure=defaultdict(dict),Counter()
    for r in rows:
        model=r["model"]
        if r["failed"]:
            failure[model]+=1
            continue
        val=(r["probability"]-r["hit"])**2 if r["task"]=="instability" else r["crps"]
        outcomes[(r["system"],r["T"])][model]=val
    names=sorted(set().union(*(set(x) for x in outcomes.values())))
    detail={name:float(np.mean([row[name] for row in outcomes.values() if name in row])) for name in names}
    event=bool(rows and rows[0]["task"]=="instability")
    reports={}
    for arm in arms:
        result={}
        for comparator in ("deterministic","context","coordinate_direct","observable_direct","@mask","@swap"):
            deltas=defaultdict(list)
            for (system,_),values in outcomes.items():
                for seed in seeds:
                    a=f"{arm}_{seed}"
                    b=(a+comparator if comparator.startswith("@") else
                       f"{comparator}_{seed}" if comparator in ("deterministic","context") else comparator)
                    if a in values and b in values:
                        deltas[system].append(values[a]-values[b])
            if deltas:
                result[comparator]=paired(deltas)
        reports[arm]=result
    support={(r["system"],r["T"]):r["hit"] for r in rows} if event else {}
    return {"means":detail,"failed":dict(failure),"paired":reports,
            "cases":len({(r["system"],r["T"]) for r in rows}),
            "hits":sum(support.values()) if event else None}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictive",action="store_true")
    args=parser.parse_args()
    _,schedule,_=experiment(args.predictive)
    name="mdcath_predictive_routing" if args.predictive else "mdcath_projection_exploration"
    folder=Path("runs")/name
    arms=("deterministic",*PREDICTIVE_ARMS) if args.predictive else ARMS
    report={}
    for fold in ("validation","test","replica"):
        raw=json.loads((folder/f"{fold}.json").read_bytes())
        by_task=defaultdict(list)
        for row in raw["all_rows"]:
            by_task[row["task"],row["forecast_ns"]].append(row)
        report[fold]={"projection":selection_metrics(raw["support"]),
                      "metrics":{t:{str(h):scores(rows,schedule["seeds"],arms)
                                    for (task,h),rows in by_task.items() if task==t} for t in TASKS},
                      "seconds":raw["forecast_seconds"]}
    dump(Path("results")/f"{name}_summary.json",report)


if __name__=="__main__":
    main()
