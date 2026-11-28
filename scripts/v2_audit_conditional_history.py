"""Compare all history policies on identical physical mappings, with raw-prefix verification."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
from time import perf_counter
import numpy as np

from prism.v2 import atlas
from prism.v2.conditional_history import ConditionalHistoryPolicy,history_options,materialize_history
from prism.v2.labels import label_future
from prism.v2.operators import execute
from prism.v2.progressive_projector import ProgressiveProjector
from prism.v2.relational_dynamics import load_model,generate_paths
from prism.v2.runtime_matched_history import RuntimeMatchedHistoryPolicy,runtime_options
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_joint_retention as base
from scripts import v2_benchmark_atlas_multitask as joint
from scripts import v2_benchmark_atlas_second_add as second
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_train_conditional_history as hist
from scripts import v2_train_open_relational_projector as graph
from scripts import v2_train_runtime_matched_history as runtime


def held_oracle(r):
    selection=[]
    for held in range(3):
        chosen=min(r["seeded"],key=lambda k:np.mean([v for i,v in enumerate(r["seeded"][k]) if i!=held]))
        selection.append(r["seeded"][chosen][held])
    return float(np.mean(selection))


def render(r,policy):
    chosen={a:hist.decision(policy,r,a)[0] for a in hist.MODES}
    score={a:r["loss"][h] for a,h in chosen.items()}
    score["outcome_held_seed"]=held_oracle(r)
    return dict(identity=r["identity"],roles=r["roles"],program=r["program"],choices=chosen,
        loss=score,H={a:r["options"][n] for a,n in chosen.items()},
        encoded={a:r["amounts"][n] for a,n in chosen.items()},
        runtime={a:sum(r["options"][n]) for a,n in chosen.items()})


def summaries(rows):
    groups=defaultdict(list)
    for r in rows:
        for role in r["roles"]:
            groups[r["identity"]["track"],r["identity"]["family"],role].append(r)
    summaries={}
    for (track,f,role),subset in sorted(groups.items()):
        proteins=defaultdict(set)
        for r in subset:
            proteins[r["identity"]["cluster"]].add(r["identity"]["system"])
        clusters=sorted(proteins)
        draws=np.random.default_rng(controls.BOOTSTRAP_SEED).integers(len(clusters),size=(5000,len(clusters)))
        means={}
        for name in subset[0]["loss"]:
            stats=defaultdict(list)
            for r in subset:
                stats[r["identity"]["system"]].append(r["loss"][name])
            means[name]=np.asarray([np.mean([np.mean(stats[p]) for p in sorted(proteins[c])]) for c in clusters])
        diff={}
        for a in ("learned","raw","mapping_fixed","outcome_held_seed","equal_learned"):
            for b in ("mapping_fixed","family_fixed","legacy","short","equal_fixed"):
                if a==b:continue
                delta=means[a]-means[b]
                diff[a+"_minus_"+b]=dict(mean=float(delta.mean()),ci95=np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist())
        phy={a:float(np.mean([r["runtime"][a] for r in subset])) for a in hist.MODES}
        enc={a:float(np.mean([r["encoded"][a] for r in subset])) for a in hist.MODES}
        summaries.setdefault(track,{}).setdefault(f,{})[role]=dict(windows=len(subset),clusters=len(clusters),
            mean={a:float(v.mean()) for a,v in means.items()},cluster_scores={a:v.tolist() for a,v in means.items()},
            paired=diff,observed_M_sizes=dict(Counter(len(r["program"]) for r in subset)),runtime_scalars=phy,
            encoded_scalars=enc,changed_vs_fixed=sum(r["choices"]["learned"]!=r["choices"]["mapping_fixed"] for r in subset),
            chosen_H={a:dict(Counter("x".join(map(str,r["H"][a])) for r in subset)) for a in hist.MODES})
    return summaries


def summarize(directory):
    cfg=base.read(directory/"config.json")
    checkpoint=base.read(directory/"fit.json")
    runtime_matched=directory==runtime.OUT
    policy=(RuntimeMatchedHistoryPolicy if runtime_matched else ConditionalHistoryPolicy).from_state(checkpoint["policy"])
    rows=[]
    jobs=sorted((directory/"development_jobs").glob("*.gz"))
    workers=0.
    programs=0
    generated=0
    for path in jobs:
        j=second.read_gzip(path)
        if j["config_sha256"]!=coverage._digest(directory/"config.json"):
            raise ValueError("mixed result protocol")
        workers+=j["worker_seconds"]
        for r in j["rows"]:
            record=render(r,policy)
            if runtime_matched and len(set(record["runtime"].values()))!=1:
                raise ValueError("matched-history audit differs in actual live queue length")
            rows.append(record)
            programs+=len(r["options"])
            generated+=len(r["new_drawn"]) if runtime_matched else len(r["options"])
    grouped=summaries(rows)
    for t,fams in grouped.items():
        for f,roles in fams.items():
            if set(roles)!=set(hist.ROLES) or any(s["windows"]!=cfg["counts"][t] for s in roles.values()):
                raise ValueError("unpaired task/mapping denominators")
    if len(jobs)!=108 or sum(len(r["roles"]) for r in rows)!=962*3*len(hist.ROLES):
        raise ValueError("incomplete development support")
    graph.writez(directory/"decisions.json.gz",rows)
    coverage._write(directory/"summary.json",dict(fit_sha256=coverage._digest(directory/"fit.json"),
        decisions_sha256=coverage._digest(directory/"decisions.json.gz"),summary_code_sha256=coverage._digest(Path(__file__)),
        by_track=grouped,task_origins=2886,mapping_roles=hist.ROLES,unique_fixed_M_origins=len(rows),per_role_windows=2886,
        scored_H_programs=programs,actual_newly_generated=generated,paths_per_H=3*graph.DRAWS,
        worker_seconds=workers,dev_jobs_sha256={p.name:coverage._digest(p) for p in jobs},failures=[]))


def replay(directory):
    runtime_matched=directory==runtime.OUT
    opts_for=runtime_options if runtime_matched else history_options
    cfg=base.read(directory/"config.json")
    history=(RuntimeMatchedHistoryPolicy if runtime_matched else ConditionalHistoryPolicy).from_state(
        base.read(directory/"fit.json")["policy"])
    selected=base.read(hist.MAP)
    policies={a:ProgressiveProjector.from_state(selected[b]) for a,b in (("open_calibrated","policy"),("open_raw","raw_policy"))}
    model=load_model(hist.FULL)
    count=Counter()
    checks=[]
    for source in sorted(hist.source_args(False,cfg),key=lambda s:(s[1]["track"],s[1]["system"])):
        root,c,a,protocol,reg=source
        windows=[w for w in reg["risk"] if w["tasks"]]
        if count[c["track"]]>=2 or not windows:
            continue
        count[c["track"]]+=1
        window=windows[0];origin=window["origin"]
        j=second.read_gzip(directory/"development_jobs"/(c["track"]+"_"+c["system"]+".json.gz"))
        saved={(r["identity"]["family"],tuple(r["program"])):r for r in j["rows"] if r["identity"]["origin"]==origin}
        shared,rep,observed,stride=joint.rebuild_prefix(root,c,reg,window,protocol,j["layout"])
        reference=shared.projected.reference
        pending=[]
        for q in shared.projected.queries:
            if q.task.id not in window["tasks"].values():
                continue
            single,pair=hist.static_maps(q,reference,observed)
            mappings=dict(target=(),static_single=single,static_pair=pair)
            for role,p in policies.items():
                mappings[role]=p.project(q.task,reference,observed,state_budget=base.CAP[q.family]).auxiliaries
            seen=set()
            for role,aux in mappings.items():
                key=tuple(graph.node_id(v) for v in aux)
                row=saved[q.family,key]
                if role not in row["roles"]:
                    raise ValueError("native structural mapping differs")
                if key in seen:
                    continue
                seen.add(key)
                actual=history.project(q.task,reference,observed,aux,state_budget=base.CAP[q.family])
                choice=hist.decision(history,row,"learned")[0]
                if list(actual.retained_frames)!=row["options"][choice]:
                    raise ValueError("public learned history decision cannot be independently reproduced")
                seeds=joint.seeds_and_blocks(q.family,protocol)[0]
                normal=np.stack([graph.noises([row["identity"]],token,seeds) for token in ("target",*key)],axis=-1)
                kinds=[q.task.observable.op,*(c_.node.op for c_ in aux)]
                refs=[float(execute(q.task.observable,reference)[0]),*(c_.reference_value for c_ in aux)]
                opts=opts_for(q.task,aux,21,base.CAP[q.family])
                if set(opts)!=set(row["options"]):
                    raise ValueError("newly reconstructed H alternatives differ")
                for n,h in opts.items():
                    m=materialize_history(q.task,reference,observed,aux,h,state_budget=base.CAP[q.family])
                    if m.mapping.variables!=actual.mapping.variables or m.retained_frames!=h:
                        raise ValueError("history choice changed the underlying physical query mapping")
                    p=generate_paths(model,kinds,[m.target_history,*m.auxiliary_histories],refs,innovations=normal)[0,...,0]
                    pending.append((q,row,n,h,p,choice,key))
        future=atlas.build_structure(rep,np.arange(origin+1,origin+51)*stride)
        if coverage._tag(rep.path)!=c["xtc_stat"]:
            raise ValueError("source identity changed before independent readout")
        for q,row,n,h,p,choice,key in pending:
            label=label_future(q.task,np.r_[q.target,execute(q.task.observable,future)],20)
            seeded=[trial.score_ensembles(q.task,q.family,p[None,None,i*graph.DRAWS:(i+1)*graph.DRAWS],[label])[0,0] for i in range(3)]
            probes=p[[0,graph.DRAWS,2*graph.DRAWS]][:,[0,24,49]]
            delta=float(np.max(np.abs(np.asarray(seeded)-row["seeded"][n])))
            delta_path=float(np.max(np.abs(probes-row["probe"][n])))
            if max(delta,delta_path)>1e-10:
                raise ValueError("direct native H replay failed")
            checks.append(dict(track=c["track"],system=c["system"],origin=origin,family=q.family,program=key,
                        policy_choice=choice,name=n,H=h,dynamic_queue_scalars=sum(h),
                        delta_score=delta,delta_probe=delta_path))
    if sorted(count.values())!=[2,2,2]:
        raise ValueError("missing native replay sites")
    coverage._write(directory/"replay.json",dict(summary_sha256=coverage._digest(directory/"summary.json"),sites=6,
                        independent_H_programs=len(checks),results=checks,failures=[]))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("study",choices=("nominal","physical"))
    p.add_argument("stage",choices=("summarize","replay"))
    a=p.parse_args()
    root=hist.OUT if a.study=="nominal" else runtime.OUT
    (summarize if a.stage=="summarize" else replay)(root)
