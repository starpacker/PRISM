"""Summarize structural instability, conditional endpoint accuracy and state supports."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from prism.instability_data import TASKS
from scripts.audit_data import dump


def average(values):
    return float(np.mean(values)) if values else None


def paired(protein, draws=3000):
    values = [np.mean(x) for x in protein.values()]
    if not values:
        return None
    samples = np.random.default_rng(9521).choice(values, (draws,len(values)),replace=True).mean(1)
    return {"difference":float(np.mean(values)), "protein_count":len(values),
            "pairs":sum(map(len,protein.values())), "interval_95":np.quantile(samples,[.025,.975]).tolist()}


def summarize(rows,primary,event):
    grouped = defaultdict(dict)
    for r in rows:
        if r["failed"]:
            continue
        metric = (r["event_probability"]-r["hit"])**2 if event else r["endpoint_crps"]
        key = (r["protein"],r["T"],r["start_ns"])
        grouped[key][r["model"]] = metric
    names = sorted(set().union(*(set(d) for d in grouped.values())))
    outcome = {m:{"score":average([row[m] for row in grouped.values() if m in row]),
                  "finite":sum(m in row for row in grouped.values())} for m in names}
    deltas = {}
    for name in names:
        if name==primary:
            continue
        differences = defaultdict(list)
        for key, row in grouped.items():
            if primary in row and name in row:
                differences[key[0]].append(row[primary]-row[name])
        deltas[name] = paired(differences)
    support = [r for r in rows if r["model"]==primary]
    result = {"means":outcome,"differences":deltas,"reference_cases":len(support),
              "failed_counts":{m:sum(r["failed"] for r in rows if r["model"]==m) for m in names}}
    if event:
        result["hits"] = sum(r["hit"] for r in support)
        result["mean_forecast_probability"] = {
            m:average([r["event_probability"] for r in rows if r["model"]==m and not r["failed"]]) for m in names}
    return result


def support_report(rows):
    table = defaultdict(dict)
    for r in rows:
        table[(r["protein"],r["T"])][r["task"]] = np.array(r["weight"])
    divergence, top, entropy = [], [], []
    for task in table.values():
        a = task["instability"]
        entropy.append(float(np.exp(-(a*np.log(np.maximum(a,1e-20))).sum(0)).mean()))
        for other in TASKS[:3]:
            b = task[other]
            divergence.append(float(abs(a-b).sum(0).mean()/2))
            top.append(float((a.argmax(0)!=b.argmax(0)).mean()))
    return {"mean_total_variation_to_basic_tasks":average(divergence),
            "fraction_slots_switch_highest_weight_group":average(top),
            "mean_effective_groups_per_instability_slot":average(entropy)}


def main():
    folder = Path("runs/mdcath_instability")
    result = {}
    for fold in ("validation","test","replica"):
        p = json.loads((folder/f"{fold}.json").read_bytes())
        cfg = p["fit"]["config"]
        prefix = "risk_conditioned" if p["fit"].get("event_readout") else "conditioned"
        primary = f"{prefix}_{cfg['seed']}"
        index = defaultdict(list)
        for r in p["metrics"]:
            index[(r["task"],r["horizon_ns"],r["start_ns"])].append(r)
        forecasts = {}
        for task in TASKS:
            metrics = {}
            for horizon in cfg["horizons_ns"]:
                rows = index[(task,horizon,2)]
                metrics[str(horizon)] = summarize(rows,primary,task=="instability")
                if task=="instability":
                    metrics[str(horizon)]["temperature"] = {
                        T:summarize([r for r in rows if r["T"]==T],primary,True)
                        for T in cfg["temperatures"]}
            forecasts[task] = metrics
        result[fold] = {"forecast":forecasts,"attention":support_report(p["projection"]),
                        "reference_availability":len(p["reference_availability"]),
                        "seconds":p["seconds"]}
    dump(Path("results/mdcath_instability_summary.json"),result)


if __name__=="__main__":
    main()
