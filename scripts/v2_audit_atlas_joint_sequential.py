"""Post-hoc stronger sequential controls for the frozen ATLAS retention comparison."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import subprocess

import numpy as np

from scripts import v2_benchmark_atlas_joint_retention as study
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_task_coverage as coverage

OUT=study.DEST/"sequential_sensitivity"
GROUPS=((0,1,2),(3,4),(5,6),(7,8))
SOURCE=("config.json","fit.json","oof.json.gz","raw.json.gz","summary.json")


def read_z(path):
    with gzip.open(path,"rt") as stream:
        return json.load(stream)


def freeze():
    OUT.mkdir(exist_ok=True)
    if (OUT/"config.json").exists():
        raise FileExistsError(OUT)
    oof=read_z(study.DEST/"oof.json.gz")
    hs={}
    for family in study.FAMILIES:
        rows=[r for r in oof if r["family"]==family]
        counts=Counter(r["cluster"] for r in rows)
        w=np.array([1/counts[r["cluster"]] for r in rows])
        loss=np.average([[np.mean(r["action_scores"][a]) for a in study.ACTIONS] for r in rows],axis=0,weights=w)
        hs[family]=[int(group[np.argmin(loss[list(group)])]) for group in GROUPS]
    coverage._write(OUT/"config.json",dict(schema="prism-atlas-sequential-posthoc-sensitivity-v1",
       registration_context="primary nine-cell development results were known; both controls fixed before computing these comparisons",
       commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
       code_sha256=coverage._digest(Path(__file__)),parents={n:coverage._digest(study.DEST/n) for n in SOURCE},
       same_action_space=study.ACTIONS,calibrated_stage_one_action_indices=hs,
       calibrated_rule="pick a single typical H for each family and physical program by mean cluster-weighted crossfit R1 loss; "
           "select spatial program using that H's frozen predicted gain, then maximize gain over legal H within chosen program",
       averaged_rule="select spatial program by unweighted mean of its legal H predicted gains, then maximize gain over H within program",
       metrics="use same matched path scores, cluster bootstrap seed and aggregation; no new model fits, data, labels or confirmation"))


def run():
    cfg=study.read(OUT/"config.json")
    if cfg["code_sha256"]!=coverage._digest(Path(__file__)) or cfg["parents"]!={s:coverage._digest(study.DEST/s) for s in SOURCE}:
        raise ValueError("sensitivity code or source changed after registration")
    cells=defaultdict(list)
    rows=read_z(study.DEST/"raw.json.gz")["rows"]
    choices=[]
    for r in rows:
        f=r["family"]
        gains=np.asarray(r["gains"])
        if study.ACTIONS[np.argmax(gains)]!=r["choices"]["joint"]:
            raise ValueError("joint decision cannot be independently reproduced")
        stages=dict(calibrated=np.argmax(gains[cfg["calibrated_stage_one_action_indices"][f]]),
                averaged=np.argmax([np.mean(gains[list(g)]) for g in GROUPS]))
        arm_choices={}
        for arm,group_index in stages.items():
            group=GROUPS[group_index]
            arm_choices[arm]=study.ACTIONS[group[np.argmax(gains[list(group)])]]
        scores={a:float(np.mean(r["action_scores"][name])) for a,name in arm_choices.items()}
        selected=dict(track=r["track"],system=r["system"],cluster=r["cluster"],origin=r["origin"],family=f,
                      choices=arm_choices,scores=scores,joint=r["scores"]["joint"],joint_action=r["choices"]["joint"])
        choices.append(selected)
        cells[r["track"],f].append(selected)
    summary={}
    for (track,f),group in cells.items():
        cluster_proteins=defaultdict(set)
        for r in group:
            cluster_proteins[r["cluster"]].add(r["system"])
        n=len(cluster_proteins)
        draws=np.random.default_rng(controls.BOOTSTRAP_SEED).integers(n,size=(5000,n))
        table={}
        for name in ("calibrated","averaged"):
            protein_deltas={}
            for r in group:
                protein_deltas.setdefault(r["system"],[]).append(r["joint"]-r["scores"][name])
            deltas=np.asarray([np.mean([np.mean(protein_deltas[p]) for p in sorted(cluster_proteins[c])])
                               for c in sorted(cluster_proteins)])
            table[name]=dict(joint_minus_sequential=float(deltas.mean()),ci95=np.quantile(deltas[draws].mean(axis=1),[.025,.975]).tolist(),
                     action_disagreements=sum(r["choices"][name]!=r["joint_action"] for r in group),windows=len(group))
        summary.setdefault(track,{})[f]=table
    coverage._write(OUT/"raw.json",dict(rows=choices))
    coverage._write(OUT/"summary.json",dict(config_sha256=coverage._digest(OUT/"config.json"),
                                         raw_sha256=coverage._digest(OUT/"raw.json"),by_track=summary))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run"))
    args=parser.parse_args()
    (freeze if args.stage=="freeze" else run)()
