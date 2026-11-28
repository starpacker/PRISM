"""Freeze ATLAS common origins and a new source/region before scoring deployed PRISM."""

from argparse import ArgumentParser
from collections import Counter,defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib

import mdtraj as md
import numpy as np
from Bio.SeqUtils import seq1

from prism.v2.taskspec import parse_task
from scripts import v2_freeze_atlas_confirmation as roster
from scripts.v2_benchmark_task_coverage import _write
from scripts.v2_replay_t03_taskspec import digest,json_file,rows_file
from scripts.v2_benchmark_atlas_rotamer import packed_write

BASE=Path("results/benchmark")
DEST=BASE/"deployed_prism_atlas_v1"
PRIOR=BASE/"atlas_neural_memory_eval_v1"
SOURCES=BASE/"atlas_t03_rotamer_v1/config.json"
CAPS={"T02":6,"T04":4,"T11":4}
EXTRA_SEED=20270111
TRAIN_SEEDS=(20261231,20270101,20270102)


def key(r):
    return r["system"],r["replica"],r["origin"],r["query"]


def targets_for_extra(top):
    residues=list(top.residues)
    names=[Counter(a.name for a in r.atoms) for r in residues]
    eligible=[j for j in range(1,len(residues)) if residues[j].chain==residues[j-1].chain and names[j-1]["C"]==1 and
              all(names[j][k]==1 for k in ("N","CA","C"))]
    if len(eligible)<4: raise ValueError("insufficient static phi support")
    tasks=[]
    for num in (1,3):
        j=eligible[len(eligible)*num//4]
        atoms=[(j-1,"C"),(j,"N"),(j,"CA"),(j,"C")]
        operands={p:dict(op="center",select={"residues":[r],"names":[n]}) for p,(r,n) in zip("abcd",atoms,strict=True)}
        tasks.append(dict(id=f"new_region_phi_{j}",observable=dict(op="torsion",**operands),prediction=dict(
            type="path",horizon_ns=5,unit="rad"),protocol=dict(observed_history_ns=2,stride_ns=.1)))
    return tasks


def new_source(root):
    rows=json_file(Path("data/splits/global_canonical.json"))["systems"]
    used,_,_=roster.exposure(rows)
    # A fresh validation system must not share a source accession, cluster or exact sequence with protected sources.
    blocked=[r for r in rows if r["split"]!="validation" or r["cluster"] in used]
    keys=lambda r:(r["cluster"],r["system"][:4].lower(),r["seq_hash"])
    clusters,pdbs,seqs=map(set,zip(*(keys(r) for r in blocked),strict=True))
    options=[r for r in rows if r["dataset"]=="ATLAS" and r["split"]=="validation" and 50<=r["n_residues"]<=160 and
             r["cluster"] not in clusters and r["system"][:4].lower() not in pdbs and r["seq_hash"] not in seqs]
    options.sort(key=lambda r:sha256(f"{EXTRA_SEED}|{r['system']}".encode()).digest())
    if not options: raise ValueError("no fresh validation source outside frozen source exclusions")
    # Entirely static selection. Local trajectory availability affects admission; its scores never do.
    for r in options:
        s=r["system"]
        pdb=Path(s)/f"{s}.pdb"
        xtc=Path(s)/f"{s}_prod_R1_fit.xtc"
        if not (root/pdb).is_file() or not (root/xtc).is_file(): continue
        top=md.load_pdb(str(root/pdb)).top
        seq="".join(seq1(res.name) for res in top.residues)
        if sha256(seq.encode()).hexdigest()!=r["seq_hash"]: raise ValueError("new static protein sequence changed")
        tasks=targets_for_extra(top)
        stat=(root/xtc).stat()
        return (dict(system=s,cluster=r["cluster"],seq_hash=r["seq_hash"],replica=1,track="extra_unseen_region",
                pdb=str(pdb),pdb_sha256=digest(root/pdb),xtc=str(xtc),
                xtc_stat=dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns)),
                tasks,len(options))
    raise ValueError("no eligible native R1 source")


def register():
    root=Path(tomllib.loads(Path("configs/local.toml").read_text())["paths"]["atlas"])
    archive=rows_file(PRIOR/"prefixes.json.gz")
    prior=json_file(PRIOR/"config.json")
    based={ (c["system"],c["replica"]):c for c in json_file(SOURCES)["cases"] if c["track"]!="train"}
    rows=[]; programs={}; cases={}
    for r in archive["rows"]:
        if r["family"] not in CAPS: continue
        rr={k:v for k,v in r.items() if k!="prefix"}
        program=archive["programs"][r["task_sha256"]]
        if parse_task(program).hash!=r["task_sha256"]:raise ValueError("changed canonical task")
        rr["native_prefix_sha256"]=sha256(np.asarray(r["prefix"],dtype="<f8").tobytes()).hexdigest()
        rows.append(rr)
        programs[r["task_sha256"]]=program
        c=based[r["system"],r["replica"]]
        cases[r["system"],r["replica"]]={k:v for k,v in c.items() if k!="queries"}
    count=Counter((r["track"],r["family"]) for r in rows)
    origins=defaultdict(set)
    for r in rows:origins[r["system"],r["replica"],r["origin"]].add(r["family"])
    if len(origins)!=962 or len(rows)!=2886 or any(v!=set(CAPS) for v in origins.values()):
        raise ValueError("frozen common denominator changed")
    if any(count[track,f]!=n for track,n in (("validation_protein",496),("validation_replica",226),("validation_replica_3",240))
           for f in CAPS): raise ValueError("changed track counts")
    extra,tasks,n_options=new_source(root)
    cases[extra["system"],1]=extra
    for raw in tasks:
        task=parse_task(raw)
        programs[task.hash]=task.raw
        for origin in range(20,951,71):
            rows.append(dict(system=extra["system"],cluster=extra["cluster"],track=extra["track"],replica=1,origin=origin,
                query=task.id,family="T02",kind="phi",task_sha256=task.hash,physical_scale=1.))
    spec=dict(schema="prism-native-deployment-common-atlas-v1",scope="development only",caps=CAPS,width=21,steps=50,
        stride_ns=.1,train_seeds=TRAIN_SEEDS,sample_seeds={f:prior["sample_seeds"][f] for f in CAPS},
        draws={f:prior["draws"][f] for f in CAPS},bootstrap=5000,bootstrap_seed=20261202,
        selection="registered common-window queries. New validation protein: hashed by seed 20270111 after excluding used clusters, "
           "PDB accessions, sequence digests and non-validation splits; 50..160 residues. Static one-quarter and three-quarter "
           "phi sites; fixed 14 non-overlapping 21+50-frame windows per site, independent of their outcomes.",
        additional_pool_size=n_options,additional_system=extra["system"],common_origins=962,new_origins=14,original_rows=2886,new_rows=28,
        fixed_controls="recompute fixed target-only using the same dynamics and cap. Retain earlier published persistence, "
           "VAR21, target-stream, fixed-space/fixed-memory, direct-task controls and four-task neural model on exact common keys.",
        arms="own, target_only, both alternative descriptions at common origins. For extra phi sites use the other static phi site as donor. "
            "True physical target is never replaced. Shared cap and W, physical target readout, noise and horizons held fixed. "
            "Report actual H and state scalars and the equal-realized-budget subset for swap comparisons.",
        units="T02 circular energy; T04 dwell-2 terminal event Brier; T11 49-lead first-onset CDF Brier. No pooling of the three error scales.",
        statistics="mean sampling seeds per window, mean all 3 dynamics fits; equal-weight windows within proteins and equal clusters per track. "
            "5000 paired cluster bootstrap, pointwise intervals. New protein descriptive only.",
        integrity="serial mapping and path digest for own; re-express as equivalent positional selectors and rename task; "
            "native isolated prefix-only replay before reference. Use typed physical output column 0. Freeze all projections/predictions before native reference pass.",
        source_files={str(p):digest(p) for p in (PRIOR/"config.json",PRIOR/"prefixes.json.gz",PRIOR/"registry.json",SOURCES,
            Path("data/splits/global_canonical.json"))},registered_by_track={t:sum(1 for r in rows if r["track"]==t) for t in sorted({r["track"] for r in rows})},
        systems=list(cases.values()),source_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    _write(DEST/"config.json",spec)
    packed_write(DEST/"queries.json.gz",dict(rows=rows,programs=programs,config_sha256=digest(DEST/"config.json")))


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("stage",choices=["freeze"])
    args=ap.parse_args()
    register()
