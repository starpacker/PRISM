"""Replay the first frozen open-policy fit from independent R1 raw geometry and compiled mapping histories."""
from argparse import Namespace
from hashlib import sha256
from pathlib import Path

import numpy as np

from prism.v2 import atlas
from prism.v2.labels import label_future
from prism.v2.operators import execute
from prism.v2.progressive_projector import ProgressiveProjector
from prism.v2.relational_dynamics import generate_paths,load_model
from scripts import v2_benchmark_atlas_joint_retention as base
from scripts import v2_benchmark_atlas_multitask as joint
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_train_open_relational_projector as new
from scripts import v2_train_progressive_projector as old


def main():
    fit=base.read(old.DEST/"fit.json")
    policy=fit["policy"]
    original=ProgressiveProjector.from_state(policy)
    raw=ProgressiveProjector.from_state(dict(policy,thresholds=[0.,0.]))
    config=base.read(old.DEST/"config.json")
    inputs=sorted(old.training_sources(config),key=lambda s:s[1]["cluster"])
    checks=[]
    for source in inputs:
        root,c,a,protocol,reg=source
        windows=[w for w in reg["risk"] if w["tasks"]]
        if not windows:
            continue
        window=windows[0]
        complete,_=joint.project_case(source)
        shared,rep,observed,stride=joint.rebuild_prefix(root,c,reg,window,protocol,joint.case_layout(complete))
        fold=config["training_cluster_folds"][c["cluster"]]
        model=load_model(new.FOLDS/f"fold_{fold}.json")
        pending=[]
        for q in shared.projected.queries:
            if q.task.id not in window["tasks"].values():
                continue
            seeds=joint.seeds_and_blocks(q.family,protocol)[0]
            ids=[dict(c,query=q.task.id,origin=window["origin"])]
            for arm,projector in (("calibrated",original),("positive_gain",raw)):
                out=projector.project(q.task,shared.projected.reference,observed,state_budget=base.CAP[q.family])
                alias=trial.parse_task(dict(q.task.raw,id="equivalent-test-description"))
                check=projector.project(alias,shared.projected.reference,observed,state_budget=base.CAP[q.family])
                if check.auxiliaries!=out.auxiliaries or check.trace!=out.trace:
                    raise ValueError("policy read a task ID")
                values=out.mapping.project(observed)
                hs=out.retained_frames
                direct=[values[-h:,k] for k,h in enumerate(hs)]
                retained=[out.target_history,*out.auxiliary_histories]
                history_difference=max(float(np.max(np.abs(u-v))) for u,v in zip(direct,retained))
                if history_difference>1e-12:
                    raise ValueError(f"standalone compiled physical suffix differs by {history_difference}")
                kinds=[v.node.op for v in out.mapping.variables]
                refs=out.mapping.project(shared.projected.reference)[0]
                tokens=["target",*(new.node_id(aux) for aux in out.auxiliaries)]
                noise=np.stack([new.noises(ids,t,seeds) for t in tokens],axis=-1)
                trajectory=generate_paths(model,kinds,retained,refs,innovations=noise)
                other=generate_paths(model,kinds,direct,refs,innovations=noise)
                path_difference=float(np.max(np.abs(trajectory-other)))
                if path_difference>1e-10:
                    raise ValueError(f"independent compiled mapping changed generated coordinates by {path_difference}")
                pending.append((q,arm,out,trajectory,history_difference,path_difference))
        future=atlas.build_structure(rep,np.arange(window["origin"]+1,window["origin"]+51)*stride)
        if coverage._tag(rep.path)!=c["xtc_stat"]:
            raise ValueError("raw source changed")
        for q,arm,out,traj,history_delta,path_delta in pending:
            label=label_future(q.task,np.r_[q.target,execute(q.task.observable,future)],20)
            scores=[trial.score_ensembles(q.task,q.family,traj[:,None,i*new.DRAWS:(i+1)*new.DRAWS,:,0],[label])[0,0] for i in range(3)]
            checks.append(dict(system=c["system"],origin=window["origin"],family=q.family,arm=arm,held_dynamics_fold=fold,
                selected=[dict(name=x.name,operator=x.node.op,atoms=x.atoms) for x in out.auxiliaries],
                trace=out.trace,state_scalars=out.state_scalars,retained=out.retained_frames,scores=scores,dimensions=traj.shape,
                full_output_sha256=sha256(traj.tobytes()).hexdigest(),compiled_history_max_abs=history_delta,compiled_path_max_abs=path_delta))
        if len(checks)==36:
            break
    if len(checks)!=36:
        raise ValueError("six R1 sites are required")
    coverage._write(old.DEST/"replay.json",dict(fit_sha256=coverage._digest(old.DEST/"fit.json"),
           kernel="separate cluster-held relational models rechecked solely for native execution, final v1 critic trained on R1",
           records=checks,failures=[]))
    print("native R1 policy calls",len(checks),"double ADD",sum(len(r["selected"])==2 for r in checks))


if __name__=="__main__":
    main()
