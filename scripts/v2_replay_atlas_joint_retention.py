"""Measure selected-only native deployment of the frozen joint-retention policies."""
from argparse import Namespace
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import tomllib

import numpy as np

from prism.v2 import atlas
from prism.v2.context_projector import context_mapping, encode_context, measure_context
from prism.v2.labels import label_future
from prism.v2.operators import execute
from prism.v2.query_projector import project_query
from scripts import v2_benchmark_atlas_joint_retention as study
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_multitask as joint
from scripts import v2_benchmark_task_coverage as coverage

ARMS = ("fixed_global","fixed_family","sequential","joint","joint_full_cap","sequential_full_cap",
        "fixed_family_full_cap","local_short","stop","target_long","swapped_next","swapped_previous")


def select(selector, rankers, current, arm, observed, shared, family_queries):
    """No observed Cartesian frames are accessed by a topology-only constant policy."""
    f=current.family
    if arm=="fixed_global":
        return selector["fixed_global"],0
    if arm in ("fixed_family","fixed_family_full_cap"):
        return selector[arm][f],0
    if arm in ("local_short","stop","target_long"):
        return {"local_short":study.NATIVE[f],"stop":0,"target_long":2}[arm],0
    source=f
    if arm in ("swapped_next","swapped_previous"):
        shift=1 if arm=="swapped_next" else -1
        source=study.FAMILIES[(study.FAMILIES.index(f)+shift)%len(study.FAMILIES)]
    q=family_queries[source]
    original=study.indices(shared)
    candidates=tuple(shared.bank[i] for i in original.values())
    target=execute(q.task.observable,observed)[None]
    context=measure_context(observed,candidates)[None]
    ix={name:i for i,name in enumerate(original)}
    features=study.descriptors(q,target,context,candidates,ix)
    gains=np.asarray([r.predict(features)[0] for r in rankers])
    seq,joint_id=study.choose(gains)
    chosen={"sequential":seq,"joint":joint_id,"swapped_next":joint_id,"swapped_previous":joint_id,
        "joint_full_cap":study.FULL_CAP[np.argmax(gains[study.FULL_CAP])],
        "sequential_full_cap":study.FULL_CAP[np.argmax(gains[[0,3,5,7]])]}[arm]
    atoms=set(q.bound.atom_indices).union(*(c.atoms for c in candidates))
    return int(chosen),len(atoms)*3*observed.n_frames


def deploy(q, name, observed, shared, models, protocol, row):
    """Project exactly one action and generate it. Timing includes the seeded innovation construction."""
    h,d=study.action_shape(q.family,name)
    channel=name.split("_")[0]
    candidate=None if channel=="target" else shared.bank[study.indices(shared)[channel]]
    tick=perf_counter()
    bound=project_query(q.task,observed,retained_frames=h)
    mapping=context_mapping(q.task,bound,candidate)
    xyz=replace(observed,xyz_nm=observed.xyz_nm[-h:])
    raw=bound.values if candidate is None else mapping.project(xyz)
    state=controls.encode(q.family,raw[:,0]/q.encoding_scale)
    if candidate is not None:
        state=np.column_stack((state,encode_context(raw[:,1:],(candidate,))))
    if h*d!=state.size or h*d>study.CAP[q.family]:
        raise ValueError("retained state violates the frozen encoded budget")
    dt_projection=perf_counter()-tick
    tick=perf_counter()
    ((_,paths,_),)=list(study.generate(q,[row],{name:state[None]},models,protocol,False))
    elapsed=perf_counter()-tick
    paths=np.stack([p[0] for p in paths])
    return paths,dict(H=h,physical_scalars=raw.size,persistent_scalars=state.size,persistent_bytes=state.nbytes,
        mapped_cartesian_scalars=3*h*len(set(bound.atom_indices)|(set(candidate.atoms) if candidate else set())),
        observed_cartesian_scalars=observed.xyz_nm.size,mapping_hash=mapping.hash,state_sha256=sha256(state.tobytes()).hexdigest(),
        projection_s=dt_projection,rng_generation_decode_s=elapsed,full_path_sha256=sha256(paths.tobytes()).hexdigest())


def main():
    dest=study.DEST
    raw=dest/"raw.json.gz"
    fit=study.read(dest/"fit.json")
    cfg=study.read(dest/"config.json")
    if study.read(dest/"summary.json")["hashes"]["raw.json.gz"]!=coverage._digest(raw):
        raise ValueError("evaluation archive hash differs from frozen result")
    with gzip.open(raw,"rt") as stream:
        archive=json.load(stream)
    rows={(r["track"],r["system"],r["origin"],r["family"]):r for r in archive["rows"]}
    layouts={(r["record"]["track"],r["record"]["system"]):r for r in archive["layouts"]}
    cases,protocol,*_=joint.load_inputs(Namespace(**{k:study.BASE/n for k,n in study.STEMS.items()}))
    sources={(c["track"],c["system"]):(c,r) for c,a,r in cases}
    root=Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
    models=study.restore_models(fit["models"])
    selector=fit["selector"]
    rankers=study.rankers_from(selector)
    outputs=[]
    for prefix in cfg["replay_origins"]:
        where=(prefix["record"]["track"],prefix["record"]["system"])
        origin=prefix["origin"]
        case,registration=sources[where]
        window=next(w for w in registration["risk"] if w["origin"]==origin)
        shared,replica,observed,stride=joint.rebuild_prefix(root,case,registration,window,protocol,layouts[where])
        family_queries={q.family:q for q in shared.projected.queries if q.task.id in window["tasks"].values()}
        pending=[]
        for f,q in family_queries.items():
            row=rows[*where,origin,f]
            for arm in ARMS:
                tick=perf_counter()
                idx,reads=select(selector,rankers,q,arm,observed,shared,family_queries)
                select_s=perf_counter()-tick
                name=study.ACTIONS[idx]
                if name!=row["choices"][arm]:
                    raise ValueError(f"deployment selected a different action for {where}, {f}, {arm}")
                paths,cost=deploy(q,name,observed,shared,models,protocol,row)
                pending.append((q,arm,name,paths,dict(cost,selection_s=select_s,
                                                selection_cartesian_scalars=reads),row))
        future=atlas.build_structure(replica,np.arange(origin+1,origin+protocol["horizon_frames"]+1)*stride)
        if coverage._tag(replica.path)!=case["xtc_stat"]:
            raise ValueError("native trajectory changed during deployment")
        for q,arm,name,paths,cost,row in pending:
            label=label_future(q.task,np.r_[q.target,execute(q.task.observable,future)],observed.n_frames-1)
            scores=[float(trial.score_ensembles(q.task,q.family,p[None,None],[label])[0,0]) for p in paths]
            delta=float(np.max(np.abs(np.asarray(scores)-row["action_scores"][name])))
            if delta>1e-10:
                raise ValueError("exclusive selected-only deployment failed to replay ensemble scores")
            outputs.append(dict(track=where[0],system=where[1],origin=origin,family=q.family,query=q.task.id,
                         arm=arm,selected_action=name,measurements=cost,max_seeded_score_difference=delta,
                         primary_scores=scores,path_shape=paths.shape))
    artifact=dest/"deployment.json"
    output=dict(protocol_sha256=coverage._digest(dest/"config.json"),model_sha256=coverage._digest(dest/"fit.json"),
        deployment_code_sha256=coverage._digest(Path(__file__)),excludes="shared static compilation, disk I/O, truth scoring",
        rows=outputs,profile={})
    for arm in ARMS:
        cells=[r["measurements"] for r in outputs if r["arm"]==arm]
        output["profile"][arm]={field:float(np.mean([r[field] for r in cells])) for field in
                ("selection_cartesian_scalars","mapped_cartesian_scalars","persistent_scalars","persistent_bytes",
                 "projection_s","selection_s","rng_generation_decode_s")}
    coverage._write(artifact,output)
    print("selected-only deployments",len(outputs),"maximum score discrepancy",max(r["max_seeded_score_difference"] for r in outputs))


if __name__=="__main__":
    main()
