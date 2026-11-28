"""Recompute the target paths of every recorded R1 program and bind their complete ensembles by digest."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from prism.v2.relational_dynamics import load_model
from scripts import v2_benchmark_atlas_joint_retention as base
from scripts import v2_benchmark_atlas_multitask as joint
from scripts import v2_benchmark_atlas_second_add as second
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_train_progressive_projector as legacy
from scripts import v2_train_open_relational_projector as trained


def verify(arg):
    s,fold=arg
    root,meta,_,protocol,_=s
    archive=second.read_gzip(trained.OUT/"jobs"/(meta["system"]+".json.gz"))
    expected={(r["identity"]["query"],r["identity"]["origin"]):r for r in archive["rows"]}
    model=load_model(trained.FOLDS/f"fold_{fold}.json")
    shared,native=base.projected_case(s)
    rows=[]
    for q in joint.batches(shared):
        batch,paths,_=trained.examine(q,shared,native,model,protocol)
        trained.score(q,batch,paths,joint.labels_for(q))
        for i,r in enumerate(batch):
            prior=expected.pop((q.task.id,r["identity"]["origin"]))
            if prior["seed_scores"]!=r["seed_scores"] or prior["probes"]!=r["probes"]:
                raise ValueError("full native rerun failed to reproduce archived seed scores and path probes exactly")
            rows.append(dict(identity=r["identity"],physical_target_path_sha256={
                   action:sha256(np.ascontiguousarray(v[i]).tobytes()).hexdigest() for action,v in paths.items()}))
    if expected:
        raise ValueError("registered R1 windows missing from full rerun")
    return rows


def main():
    cfg=base.read(trained.OUT/"config.json")
    if cfg["parents"]!=trained.parents():
        raise ValueError("a frozen training or kernel dependency changed")
    tick=perf_counter()
    args=[(s,cfg["training_cluster_folds"][s[1]["cluster"]]) for s in legacy.training_sources(cfg)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows=[r for chunk in pool.map(verify,args) for r in chunk]
    if len(rows)!=687:
        raise ValueError("incorrect complete R1 denominator")
    output=trained.OUT/"target_path_hashes.json.gz"
    trained.writez(output,dict(dtype="little-endian float64 on recorded CPU",shape=[3*trained.DRAWS,50],rows=rows))
    programs=sum(len(r["physical_target_path_sha256"]) for r in rows)
    coverage._write(trained.OUT/"full_replay.json",dict(training_sha256=coverage._digest(trained.OUT/"fit.json"),
        hashes_sha256=coverage._digest(output),audit_code_sha256=coverage._digest(Path(__file__)),windows=len(rows),
        programs=programs,exact_seed_scores=programs*3,complete_trajectory_digests=programs,
        trajectories=programs*3*trained.DRAWS,elapsed_s=perf_counter()-tick,failures=[]))
    print("Exact full native target-ensemble replay",len(rows),"task windows",programs,"programs")


if __name__=="__main__":
    main()
