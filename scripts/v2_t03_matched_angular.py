"""Train and score torsion kinetics at the same three-frame retained budget."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from prism.v2 import atlas
from prism.v2.operators import execute
from prism.v2.taskspec import parse_task
from scripts import v2_benchmark_atlas_rotamer as angular
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_evaluate_deployed_prism as deploy
from scripts import v2_rollout_proposed_t03 as rollout
from scripts import v2_train_region_proposer as base
from scripts.v2_benchmark_atlas_second_add import read_gzip
from scripts.v2_train_open_relational_projector import writez

DEST=rollout.DEST/"matched_angular"


def freeze():
    prior,cfg=rollout.registered()
    sources=[Path(__file__),Path(angular.__file__),rollout.DEST/"fit.json",rollout.DEST/"forecasts.json.gz"]
    coverage._write(DEST/"config.json",dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        parent_config_sha256=cfg["sha256"],sources={str(p):base.file_hash(p) for p in sources},
        rule="Post-development diagnostic. Use the same learned direct physical mappings, three retained chi1 "
             "angles and 120 canonical R1 training proteins. Replace one-step Gaussian dynamics with the "
             "registered operator-specific circular duration kernel. Same Brier, timing, eligibility and seeds.",
        physical_input="No geometries are opened during forecasting. Use only the three angles already sealed for "
                       "each learned direct mapping. Current angle, previous basin and capped residence counter "
                       "are the three carried scalars in the native angular implementation."))


def registered():
    prior,cfg=rollout.registered()
    path=DEST/"config.json"
    own=base.read(path)
    if cfg["sha256"]!=own["parent_config_sha256"] or any(base.file_hash(Path(p))!=h for p,h in own["sources"].items()):
        raise ValueError("matched angular sources changed")
    return prior,cfg,base.file_hash(path)


def trace_counts(case):
    root=deploy.source_root()
    rep,stride=base.kernel.geometry(root,case)
    coords=atlas.build_structure(rep,np.arange(0,rep.n_frames,stride))
    counts=np.zeros((4,angular.BINS,angular.BINS),dtype=np.int64)
    tasks=[parse_task(base.rotamer_dsl(q)) for q in base.rotamer.native_queries(root,case)]
    for task in tasks:
        v=execute(task.observable,coords)
        bins=angular.angle_bins(v)
        ages=angular.bucket(angular.dwell_ages(angular.core(v)))
        np.add.at(counts,(ages[:-1],bins[:-1],bins[1:]),1)
    return case["cluster"],counts


def train():
    prior,_,stamp=registered()
    then=perf_counter()
    with ProcessPoolExecutor(max_workers=12) as pool:
        parts=list(pool.map(trace_counts,prior["train"]))
    counts=np.sum([x for _,x in parts],axis=0)
    individual=counts.sum(axis=0)+np.eye(angular.BINS)
    individual/=individual.sum(axis=-1,keepdims=True)
    durations=counts+16*individual[None]
    durations/=durations.sum(axis=-1,keepdims=True)
    cdf=np.cumsum(durations,axis=-1)
    cdf[...,-1]=1
    coverage._write(DEST/"fit.json",dict(config_sha256=stamp,counts=counts.tolist(),transition=cdf.tolist(),
        sources=len(parts),transitions=int(counts.sum()),seconds=perf_counter()-then))


def forecast():
    _,cfg,stamp=registered()
    state=base.read(DEST/"fit.json")
    if state["config_sha256"]!=stamp:
        raise ValueError("wrong angular weights")
    transition=np.asarray(state["transition"])
    src=read_gzip(rollout.DEST/"forecasts.json.gz")["rows"]
    results=[]
    then=perf_counter()
    for r in src:
        selected=r["arms"]["component_proposer"]
        if not selected["direct"]:
            raise ValueError("angular kinetics diagnostic requires directly selected chi1")
        prefix=np.asarray(selected["retained"])
        if len(prefix)!=3 or angular.initial_basin(prefix)!=r["initial_basin"]:
            raise ValueError("sealed observed window has the wrong retained state")
        cdfs=[]
        for seed in cfg["seeds"]:
            from hashlib import sha256
            key=":".join(str(x) for x in (*rollout.key(r),seed))
            rng=np.random.default_rng(int.from_bytes(sha256(key.encode()).digest()[:8],"big"))
            draws=rng.random((cfg["draws"],cfg["horizon_frames"],2))
            path=angular.angular_paths(prefix,transition,draws)
            cdfs.append(angular.onsets(path,r["initial_basin"]).mean(axis=0).tolist())
        results.append(dict(**{k:r[k] for k in ("system","cluster","track","replica","origin","query")},
                            cdf=cdfs))
    path=DEST/"forecast.json.gz"
    if path.exists():
        raise FileExistsError(path)
    writez(path,dict(rows=results,fit_sha256=base.file_hash(DEST/"fit.json"),seconds=perf_counter()-then))


def evaluate():
    _,cfg,stamp=registered()
    packed=read_gzip(DEST/"forecast.json.gz")
    if packed["fit_sha256"]!=base.file_hash(DEST/"fit.json") or cfg["reference_sha256"]!=base.file_hash(rollout.REFERENCE/"raw.json.gz"):
        raise ValueError("wrong label or forecast fingerprint")
    labels={rollout.key(r):r for r in read_gzip(rollout.REFERENCE/"raw.json.gz")["rows"]}
    baseline={rollout.key(r):r["score"] for r in read_gzip(rollout.DEST/"scores.json.gz")}
    rows=[]
    for r in packed["rows"]:
        identity=rollout.key(r)
        onset=labels[identity]["event_lead"]
        outcome=np.arange(1,50)>=(onset if onset is not None else 50)
        score=float(np.mean((np.asarray(r["cdf"])-outcome)**2))
        rows.append(dict(**{k:r[k] for k in ("system","cluster","track","replica","origin","query")},
                         score=score,old=baseline[identity]))
    report={}
    for role in sorted({r["track"] for r in rows}):
        group=[r for r in rows if r["track"]==role]
        clusters=defaultdict(list)
        for r in group:
            clusters[r["cluster"]].append(r)
        draws=np.random.default_rng(20261128).integers(len(clusters),size=(5000,len(clusters)))
        differences={}
        for arm in ("component_proposer","ridge_proposer","component_indirect","component_swapped","var21","angular_duration","direct_hgb"):
            d=np.array([np.mean([r["score"]-r["old"][arm] for r in rs]) for rs in clusters.values()])
            differences[arm]=dict(delta=float(d.mean()),ci95=np.quantile(d[draws].mean(axis=1),[.025,.975]).tolist())
        report[role]=dict(windows=len(group),clusters=len(clusters),
            score=float(np.mean([np.mean([r["score"] for r in group]) for group in clusters.values()])),
            contrasts=differences)
    path=DEST/"scores.json.gz"
    if path.exists():
        raise FileExistsError(path)
    writez(path,rows)
    coverage._write(DEST/"summary.json",dict(total=len(rows),config_sha256=stamp,
        forecast_sha256=base.file_hash(DEST/"forecast.json.gz"),scores_sha256=base.file_hash(path),tracks=report))
    print(report,flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","train","forecast","evaluate"))
    {"freeze":freeze,"train":train,"forecast":forecast,"evaluate":evaluate}[parser.parse_args().stage]()
