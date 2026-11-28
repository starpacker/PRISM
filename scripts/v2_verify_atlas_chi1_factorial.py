"""Independently pair each seed/window of the chi1 loss-by-coupling experiment."""
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.v2_benchmark_task_coverage import _digest,_write

DEST=Path("results/benchmark/atlas_chi1_coupled_passage_v1")


def verify(dest):
    summary=json.loads((dest/"summary.json").read_bytes())
    cfg=json.loads((dest/"config.json").read_bytes())
    rows={}
    for seed in cfg["seeds"]:
        with gzip.open(dest/f"seed_{seed}.raw.json.gz","rt") as f:
            for r in json.load(f)["rows"]:
                entry=rows.setdefault(tuple(r["identity"]),dict(family=r["family"],by_seed={}))
                if seed in entry["by_seed"]:
                    raise ValueError("duplicated seed/window in independent audit")
                entry["by_seed"][seed]=r["seeded"]
    cells=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for (system,cluster,replica,track,query,origin),r in rows.items():
        if set(r["by_seed"])!=set(cfg["seeds"]):
            raise ValueError("incomplete common training seeds")
        for arm in cfg["arms"]:
            for metric in r["by_seed"][cfg["seeds"][0]][arm]:
                draws=[v for seed in cfg["seeds"] for v in r["by_seed"][seed][arm][metric]]
                if len(draws)!=9:
                    raise ValueError("unmatched 3x3 sampling")
                cells[track,r["family"],metric][cluster][arm].append(sum(draws)/9)
    max_macro=max_paired=0.
    checked=0
    for (track,f,metric),clusters in cells.items():
        registered=summary["roles"][track][f][metric]
        order=sorted(clusters)
        means={arm:np.array([sum(clusters[c][arm])/len(clusters[c][arm]) for c in order]) for arm in cfg["arms"]}
        rng=np.random.default_rng(cfg["bootstrap_seed"])
        draw=rng.choice(len(order),size=(5000,len(order)),replace=True)
        for arm,values in means.items():
            max_macro=max(max_macro,abs(float(values.mean())-registered["macro"][arm]))
        values={"joint_passage-joint_energy":means["joint_passage"]-means["joint_energy"],
                "diagonal_passage-diagonal_energy":means["diagonal_passage"]-means["diagonal_energy"],
                "joint_passage-diagonal_passage":means["joint_passage"]-means["diagonal_passage"],
                "joint_energy-diagonal_energy":means["joint_energy"]-means["diagonal_energy"]}
        values["interaction"]=values["joint_passage-diagonal_passage"]-values["joint_energy-diagonal_energy"]
        for name,delta in values.items():
            record=registered["coupling_by_passage_interaction"] if name=="interaction" else registered["paired"][name]
            ci=np.percentile(delta[draw].mean(axis=1),[2.5,97.5])
            max_paired=max(max_paired,abs(float(delta.mean())-record["mean"]),float(np.max(np.abs(ci-record["ci95"]))))
            checked+=1
    if len(rows)!=3923 or max(max_macro,max_paired)>1e-12:
        raise ValueError("independent factorial statistics disagree")
    return dict(identities=len(rows),metrics_by_track=len(cells),new_macro_estimates=len(cells)*4,
                independent_paired_intervals=checked,largest_macro_error=max_macro,largest_contrast_or_interval_error=max_paired,
                code_sha256=_digest(Path(__file__)),summary_sha256=_digest(dest/"summary.json"))


if __name__=="__main__":
    report=verify(DEST)
    _write(DEST/"factorial_audit.json",report)
    print(report)
