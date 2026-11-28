"""Register and measure a v2.0 AND task on matched native ATLAS origins."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess

import numpy as np

from prism.v2 import atlas
from prism.v2.compound_rotamer import JointRotamerTask
from prism.v2.labels import circular_initial_core
from prism.v2.operators import execute
from prism.v2.taskspec import parse_task
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_evaluate_deployed_prism as deploy
from scripts import v2_train_region_proposer as base
from scripts.v2_benchmark_atlas_second_add import read_gzip
from scripts.v2_train_open_relational_projector import writez

DEST=base.DEST.with_name("atlas_compound_rotamer_v1")
OLD=base.DEST.with_name("atlas_t03_rotamer_v1")


def freeze():
    cfg=base.frozen()
    sources=[base.CONFIG,OLD/"config.json",Path(__file__),Path("prism/v2/compound_rotamer.py")]
    coverage._write(DEST/"config.json",dict(commit=subprocess.check_output(
        ["git","rev-parse","HEAD"],text=True).strip(),
        sources={str(p):base.file_hash(p) for p in sources},existing_label_sha256=base.file_hash(OLD/"raw.json.gz"),
        task="AND of the two preexisting T03 chi1 passages on a protein. Same original risk condition "
             "for each, paired origins; the first joint hit is the later child onset, or right-censored. "
             "Predict curves by applying AND within the same generated draw, then averaging.",
        horizon_ns=5,observed_ns=2,stride_ns=.1,primary="Joint CDF Brier at all 49 identifiable leads",
        split="120 canonical R1 training proteins; existing 111 R1/R2/R3 development trajectories; "
              "no confirmation or test data used"))


def measure_case(case):
    root=deploy.source_root()
    tasks=[parse_task(base.rotamer_dsl(q)) for q in base.rotamer.native_queries(root,case)]
    joint=JointRotamerTask(tuple(tasks))
    rep,stride=base.kernel.geometry(root,case)
    full=atlas.build_structure(rep,np.arange(0,rep.n_frames,stride))
    y=np.stack([execute(t.observable,full) for t in tasks])
    threshold=tasks[0]
    rows=[]
    for origin in coverage.window_origins(full.n_frames,threshold.protocol.history_frames,threshold.horizon_frames):
        prefixes=y[:,origin-threshold.protocol.history_frames+1:origin+1]
        eligible=all(circular_initial_core(t,p) is not None for t,p in zip(tasks,prefixes,strict=True))
        first=joint.observed_onset(prefixes,y[:,origin+1:origin+1+threshold.horizon_frames]) if eligible else None
        rows.append(dict(origin=origin,eligible=eligible,lead=first))
    return dict(**{k:case[k] for k in ("system","cluster","track","replica")},task_hashes=[t.hash for t in tasks],
                site_queries=[t.id for t in tasks],rows=rows)


def measure(workers):
    prior=base.frozen()
    path=DEST/"config.json"
    cfg=base.read(path)
    if any(base.file_hash(Path(p))!=h for p,h in cfg["sources"].items()) or cfg["existing_label_sha256"]!=base.file_hash(OLD/"raw.json.gz"):
        raise ValueError("joint eligibility snapshot changed")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        sources=list(pool.map(measure_case,prior["train"]+prior["development"]))
    archive=defaultdict(dict)
    for x in read_gzip(OLD/"raw.json.gz")["rows"]:
        archive[x["system"],x["replica"],x["origin"]][x["query"]]=x["event_lead"]
    counts=defaultdict(Counter)
    positives=defaultdict(set)
    for source in sources:
        role=source["track"]
        counts[role]["trajectories"]+=1
        for row in source["rows"]:
            counts[role]["registered"]+=1
            if row["eligible"]:
                counts[role]["eligible"]+=1
            if row["lead"] is not None:
                counts[role]["positive"]+=1
                positives[role].add(source["cluster"])
            if role!="train":
                labels=archive.get((source["system"],source["replica"],row["origin"]),{})
                if row["eligible"]!=(set(labels)==set(source["site_queries"])):
                    raise ValueError("joint risk does not match independent child score archive")
                lead=max(labels.values()) if len(labels)==2 and all(x is not None for x in labels.values()) else None
                if lead!=row["lead"]:
                    raise ValueError("joint onset does not match independent child onset times")
    output=DEST/"coverage.json.gz"
    if output.exists():
        raise FileExistsError(output)
    writez(output,sources)
    coverage._write(DEST/"summary.json",dict(config_sha256=base.file_hash(path),rows_sha256=base.file_hash(output),
        by_role={k:dict(v,positive_clusters=len(positives[k])) for k,v in counts.items()}))
    print(dict(counts),flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","measure"))
    parser.add_argument("--workers",type=int,default=12)
    args=parser.parse_args()
    if args.stage=="freeze":
        freeze()
    else:
        measure(args.workers)
