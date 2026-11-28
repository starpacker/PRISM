"""Freeze matched scalar-slot H layouts and supplement only the missing paired physical forecasts."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import subprocess
from time import perf_counter
import numpy as np

from prism.v2.conditional_history import history_feature_batch,widths
from prism.v2.operators import execute
from prism.v2.relational_dynamics import load_model,generate_paths
from prism.v2.runtime_matched_history import runtime_options
from scripts import v2_benchmark_atlas_joint_retention as base
from scripts import v2_benchmark_atlas_multitask as joint
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_second_add as second
from scripts import v2_benchmark_atlas_space_time as spacetime
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_train_conditional_history as hist
from scripts import v2_train_open_relational_projector as graph

OUT=base.BASE/"atlas_runtime_matched_history_v1"
SCRIPT=Path(__file__).resolve()


def parents():
    paths=(SCRIPT,hist.OUT/"config.json",hist.OUT/"fit.json",coverage.ROOT/"prism/v2/runtime_matched_history.py",
           coverage.ROOT/"prism/v2/conditional_history.py",Path(hist.__file__),Path(graph.__file__))
    return {str(p.resolve().relative_to(coverage.ROOT)):coverage._digest(p) for p in paths}


def freeze():
    OUT.mkdir(exist_ok=True)
    if (OUT/"config.json").exists():
        raise FileExistsError(OUT)
    cfg=base.read(hist.OUT/"config.json")
    coverage._write(OUT/"config.json",dict(schema="prism-atlas-exact-chart-queue-history-v1",parents=parents(),
        code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),training_cluster_folds=cfg["training_cluster_folds"],
        counts=cfg["counts"],roles=hist.ROLES,cap=cfg["cap"],workers=8,
        timing="same-M nominal-budget protocol and train H fit were available, development execution was running or finished; developer primary scores not examined before registering this sensitivity",
        stored_state="The relational kernel stores one float per retained physical timepoint of each active variable, including tangent-chart torsions. Keep sum(H_i) exactly equal to the frozen legacy allocation for every M, and satisfy its original 6/4 encoded allowance.",
        alternatives="all positive ordered allocations with the same number of actual chart slots and existing nominal/source-time bounds. For T02/one auxiliary allow H=(2,2),(1,3). For T02/two auxiliaries allow (2,1,1),(1,2,1),(1,1,2). Pure target has only legacy at matched cost.",
        refit="reuse only same program, same exact H tuple and same settled ensemble where available; compute missing H variants on original held R1 kernels. Refit adaptive critic, strong typed M fallback and all inner scales on train before new development scores.",
        metric="same physical tasks, same 229 training + 962 development origins, 3 MC seeds x32, same prefix and per-variable paired innovations; per-task and protocol statistics, exact budget verification and native replay"))


def supplement(q,shared,native,model,protocol,input_rows):
    wanted=defaultdict(list)
    for r in input_rows:
        wanted[tuple(r["program"])].append(r)
    starts=np.asarray(q.starts)
    ids=spacetime.batch_ids(shared.projected,q)
    origins={o:i for i,o in enumerate(starts)}
    indices=starts[:,None]-20+np.arange(21)
    obs=replace(native,xyz_nm=native.xyz_nm[indices[0]])
    _,lib,_=graph.graph(q,shared.projected.reference,obs)
    cap=base.CAP[q.family]
    unique,inv=np.unique(indices,return_inverse=True)
    permitted=replace(native,xyz_nm=native.xyz_nm[unique])
    used={k for key in wanted for k in key}
    vals={"target":q.target[indices]}|{k:execute(lib[k].node,permitted)[inv.reshape(indices.shape)] for k in used}
    refs={"target":float(execute(q.task.observable,shared.projected.reference)[0])}|{k:lib[k].reference_value for k in used}
    normals={k:graph.noises(ids,k,joint.seeds_and_blocks(q.family,protocol)[0]) for k in vals}
    labels=joint.labels_for(q)
    result=[]
    for program,rows in wanted.items():
        aux=tuple(lib[k] for k in program)
        dims=widths(q.task,len(aux))
        new=runtime_options(q.task,aux,21,cap)
        used_cost=sum(new["legacy"])
        index=[origins[r["identity"]["origin"]] for r in rows]
        keys=("target",*program)
        values=[vals[k][index] for k in keys]
        amounts={n:sum(d*h for d,h in zip(dims,hs,strict=True)) for n,hs in new.items()}
        if any(sum(h)!=used_cost for h in new.values()) or max(amounts.values())>cap:
            raise ValueError("actual scalar or encoded budget discrepancy")
        features={n:history_feature_batch(q.task,aux,values,h,new["legacy"],cap) for n,h in new.items()}
        previous={tuple(h):n for n,h in rows[0]["options"].items()}
        fresh={a:hs for a,hs in new.items() if hs not in previous}
        pending={}
        if fresh:
            normal=np.stack([normals[k][index] for k in keys],axis=-1)
            kinds=[q.task.observable.op,*(c.node.op for c in aux)]
            anchors=[refs[k] for k in keys]
            for name,h in fresh.items():
                paths=generate_paths(model,kinds,[z[:,-l:] for z,l in zip(values,h)],anchors,innovations=normal)[...,0]
                pending[name]=np.ascontiguousarray(paths)
        new_rows=[dict(r,options=new,amounts=amounts,equal_names=list(new),loss={},seeded={},probe={},
                    physical_slots=used_cost,features={a:z[i].tolist() for a,z in features.items()},
                    reused=[a for a,h in new.items() if h in previous],new_drawn=list(fresh)) for i,r in enumerate(rows)]
        for i,(old,r) in enumerate(zip(rows,new_rows,strict=True)):
            for a,h in new.items():
                if h in previous:
                    old_name=previous[h]
                    for v in ("loss","seeded","probe"):
                        r[v][a]=old[v][old_name]
        hist.score(q,[(index,new_rows,pending)],labels)
        result.extend(new_rows)
    return result


def job(args):
    source,fold,config_sha=args
    _,c,_,protocol,_=source
    train=c["track"]=="train"
    where=("train_jobs" if train else "development_jobs")
    src=hist.OUT/where/(c["track"]+"_"+c["system"]+".json.gz")
    dest=OUT/where/src.name
    if dest.exists():
        rec=second.read_gzip(dest)
        if rec["config_sha256"]!=config_sha or rec["prior_sha256"]!=coverage._digest(src):
            raise ValueError("previous receipt does not match")
        return len(rec["rows"])
    old=second.read_gzip(src)
    if old["config_sha256"]!=coverage._digest(hist.OUT/"config.json"):
        raise ValueError("different nominal-study protocol")
    by_query=defaultdict(list)
    for r in old["rows"]:
        by_query[r["identity"]["query"]].append(r)
    tick=perf_counter()
    model=load_model(graph.FOLDS/f"fold_{fold}.json" if train else hist.FULL)
    shared,native=base.projected_case(source)
    rows=[]
    for q in joint.batches(shared):
        rows.extend(supplement(q,shared,native,model,protocol,by_query.pop(q.task.id)))
    if by_query or len(rows)!=len(old["rows"]):
        raise ValueError("fixed-M denominator changed")
    graph.writez(dest,dict(config_sha256=config_sha,prior_sha256=coverage._digest(src),cluster=c["cluster"],system=c["system"],
        track=c["track"],fold=fold,layout=old["layout"],rows=rows,worker_seconds=perf_counter()-tick))
    return len(rows)


def measure(train):
    cfg=base.read(OUT/"config.json")
    if cfg["parents"]!=parents() or (not train and not (OUT/"fit.json").exists()):
        raise ValueError("missing independent registration or fitted R1 policy")
    (OUT/("train_jobs" if train else "development_jobs")).mkdir(exist_ok=True)
    args=[(s,cfg["training_cluster_folds"].get(s[1]["cluster"]) if train else None,coverage._digest(OUT/"config.json"))
          for s in hist.source_args(train,cfg)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i,n in enumerate(pool.map(job,args)):
            if (i+1)%25==0 or i+1==len(args):print(i+1,"of",len(args),flush=True)


def train():
    if (OUT/"fit.json").exists() or base.read(OUT/"config.json")["parents"]!=parents():
        raise ValueError("frozen inputs differ or fit already exists")
    jobs=[second.read_gzip(p) for p in sorted((OUT/"train_jobs").glob("*.gz"))]
    rows=[dict(r,fold=j["fold"]) for j in jobs for r in j["rows"]]
    if len(jobs)!=30 or len({controls._window_key(r["identity"]) for r in rows})!=687:
        raise ValueError("incomplete training denominator")
    tick=perf_counter()
    state,grid=hist.fit_policy(rows)
    nested={str(f):hist.fit_policy([r for r in rows if r["fold"]!=f])[0] for f in range(5)}
    coverage._write(OUT/"fit.json",dict(config_sha256=coverage._digest(OUT/"config.json"),policy=state,fold_policies=nested,
        class_name="prism.v2.runtime_matched_history.RuntimeMatchedHistoryPolicy",crossfit_grid=grid,
        row_count=len(rows),jobs_sha256={p.name:coverage._digest(p) for p in (OUT/"train_jobs").glob("*.gz")},
        fit_and_nested_seconds=perf_counter()-tick,source_worker_seconds=sum(j["worker_seconds"] for j in jobs)))
    print("Matched operating queue:",state["threshold"],len(rows),"training M/origins")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("stage",choices=("freeze","measure_train","train","measure_development"))
    stage=p.parse_args().stage
    {"freeze":freeze,"measure_train":lambda:measure(True),"train":train,"measure_development":lambda:measure(False)}[stage]()
