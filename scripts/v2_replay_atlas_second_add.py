"""Run selected progressive branches on raw, legal prefixes with explicit ADD and STOP states."""
from argparse import Namespace
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import tomllib

import numpy as np

from prism.v2 import atlas
from prism.v2.context_projector import context_mapping, encode_context, measure_context
from prism.v2.labels import label_future
from prism.v2.operators import execute
from prism.v2.query_projector import project_query
from scripts import v2_benchmark_atlas_second_add as study
from scripts import v2_benchmark_atlas_joint_retention as base
from scripts import v2_benchmark_atlas_multitask as joint
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_task_coverage as coverage


def deploy(q,arm,observed,shared,row,single,paired,one_models,two_models,protocol):
    begin=perf_counter()
    ix=base.indices(shared)
    chosen=tuple(shared.bank[i] for i in ix.values())
    ctx=measure_context(observed,chosen)[None]
    descriptors=base.descriptors(q,execute(q.task.observable,observed)[None],ctx,chosen,{n:i for i,n in enumerate(ix)})
    gains={a:float(single[base.ACTIONS.index(a)].predict(descriptors)[0]) for a in study.SINGLE}
    programs,_=study.pair_programs(q,shared)
    pair_gain={n:float(paired[n].predict(descriptors)[0]) for n in programs if n in paired and (q.model_group,n) in two_models}
    greedy,joint_action=study.decide(gains,pair_gain)
    action=greedy if arm=="greedy" else joint_action
    if action!=row["choices"][arm]:
        raise ValueError("progressive execution failed to reproduce learned policy on raw Cartesian prefix")
    select_s=perf_counter()-begin
    tick=perf_counter()
    long_h,_=base.action_shape(q.family,"target_long")
    target=project_query(q.task,observed,retained_frames=long_h)
    state=controls.encode(q.family,target.values[:,0]/q.encoding_scale)
    cap=base.CAP[q.family]
    selected=[]
    steps=[]
    def record(op,variable=None):
        if state.size!=cap:
            raise ValueError("projected state violates the exact running budget")
        steps.append(dict(action=op,variable=variable,encoded_scalars=int(state.size),state_shape=list(state.shape),
                          state_sha256=sha256(state.tobytes()).hexdigest()))
    record("start_target")
    if "+" in action:
        parts=action.split("+")
        first=max(parts,key=lambda n:gains[n+"_2"])
        if arm=="greedy" and first+"_2"!=max(gains,key=gains.get):
            raise ValueError("a greedy two-ADD program must be reachable from the best accepted singleton")
        selected=[first,next(n for n in parts if n!=first)]
    elif action!="target_long":
        selected=[action.split("_")[0]]
    if selected:
        a=shared.bank[ix[selected[0]]]
        target=project_query(q.task,observed,retained_frames=2)
        mapping=context_mapping(q.task,target,a)
        physical=mapping.project(replace(observed,xyz_nm=observed.xyz_nm[-2:]))
        z=controls.encode(q.family,physical[:,0]/q.encoding_scale)
        u=encode_context(physical[:,1:],(a,))
        state=np.column_stack((z,u))
        record("ADD",selected[0])
    if len(selected)==2:
        b=shared.bank[ix[selected[1]]]
        a=shared.bank[ix[selected[0]]]
        if not set(a.atoms).isdisjoint(b.atoms):
            raise ValueError("second ADD overlaps first auxiliary")
        value=execute(b.node,replace(observed,xyz_nm=observed.xyz_nm[-1:]))
        second=float(encode_context(value[:,None],(b,))[0,0])
        retained={selected[0]:state[-1,-1],selected[1]:second}
        # Discard first auxiliary's old frame, preserving only the two target frames and the chosen auxiliaries' present values.
        state=np.r_[state[:,:-1].ravel(),[retained[name] for name in action.split("+")]]
        record("ADD",selected[1])
    record("STOP")
    project_s=perf_counter()-tick
    tick=perf_counter()
    if len(selected)==2:
        noise=study.innovations(q,[row],protocol,False)
        paths=study.paths_for(q,state[None],noise,two_models[q.model_group,action])
    else:
        ((_,paths,_),)=list(base.generate(q,[row],{action:state[None]},one_models,protocol,False))
    run_s=perf_counter()-tick
    return action,steps,paths,dict(selection_s=select_s,staged_projection_s=project_s,generate_rng_decode_s=run_s)


def main():
    fit=base.read(study.DEST/"fit.json")
    cfg=base.read(study.DEST/"config.json")
    parent=base.read(base.DEST/"fit.json")
    single,paired=base.rankers_from(parent["selector"]),study.load_rankers(fit["rankers"])
    one_models,two_models=base.restore_models(parent["models"]),study.restore(fit["models"])
    rows=study.read_gzip(study.DEST/"raw.json.gz")
    prior=study.read_gzip(base.DEST/"raw.json.gz")
    layouts={(r["record"]["track"],r["record"]["system"]):r for r in prior["layouts"]}
    singles={controls._window_key(r):r for r in prior["rows"]}
    # Score-blind audit coverage: first window per track, family, topology-available pair program, policy and learnable action.
    sites={}
    for r in sorted(rows,key=lambda v:(v["track"],v["system"],v["origin"],v["family"])):
        for arm in ("greedy","joint"):
            signature=r["track"],r["family"],arm,r["choices"][arm]
            sites.setdefault(signature,(r["system"],r["origin"]))
    group={}
    for (track,f,arm,action),(system,origin) in sites.items():
        group.setdefault((track,system,origin),[]).append((f,arm))
    root=Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
    cases,protocol,*_=joint.load_inputs(Namespace(**{k:base.BASE/n for k,n in base.STEMS.items()}))
    sources={(c["track"],c["system"]):(c,r) for c,a,r in cases}
    lookup={(r["track"],r["system"],r["origin"],r["family"]):r for r in rows}
    results=[]
    for (track,system,origin),audits in group.items():
        where=track,system
        case,reg=sources[where]
        win=next(x for x in reg["risk"] if x["origin"]==origin)
        shared,replica,observed,stride=joint.rebuild_prefix(root,case,reg,win,protocol,layouts[where])
        queries={q.family:q for q in shared.projected.queries if q.task.id in win["tasks"].values()}
        pending=[]
        for f,arm in audits:
            q=queries[f]
            row=lookup[track,system,origin,f]
            action,steps,paths,times=deploy(q,arm,observed,shared,row,single,paired,one_models,two_models,protocol)
            pending.append((q,row,arm,action,steps,paths,times))
        future=atlas.build_structure(replica,np.arange(origin+1,origin+protocol["horizon_frames"]+1)*stride)
        if coverage._tag(replica.path)!=case["xtc_stat"]:
            raise ValueError("source changed during staged deployment")
        for q,row,arm,action,steps,paths,times in pending:
            label=label_future(q.task,np.r_[q.target,execute(q.task.observable,future)],20)
            values=[trial.score_ensembles(q.task,q.family,p[:,None],[label])[0,0] for p in paths]
            truth=(row["scores"][action] if "+" in action else singles[controls._window_key(row)]["action_scores"][action])
            delta=float(np.max(np.abs(np.asarray(values)-truth)))
            if delta>1e-10:
                raise ValueError("staged-only selected branch changed a main score")
            results.append(dict(track=track,system=system,origin=origin,family=q.family,policy=arm,
                action=action,steps=steps,wall_s=times,score_max_delta=delta,draws=paths[0].shape[1],
                full_forecast_sha256=sha256(np.stack(paths).tobytes()).hexdigest()))
    coverage._write(study.DEST/"progressive_deployment.json",dict(source_sha256=coverage._digest(Path(__file__)),
        parents={s:coverage._digest(study.DEST/s) for s in ("config.json","fit.json","summary.json","raw.json.gz")},
        sampling="score-blind first observed action per track, family and policy; profile diagnostic only",
        sites=len(group),routes=len(results),add_counts=dict(Counter(sum(s["action"]=="ADD" for s in r["steps"]) for r in results)),
        results=results))
    print(len(results),"exclusive progressive branches across",len(group),"raw native origins")
    

if __name__=="__main__":
    main()
