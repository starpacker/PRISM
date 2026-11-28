"""Regenerate R1 action utilities with an external-fold interacting kernel and genuinely open physical programs."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import gzip
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib

import numpy as np

from prism.v2 import atlas
from prism.v2.labels import label_future
from prism.v2.operators import execute
from prism.v2.progressive_projector import (ProgressiveProjector, allocate_history, bounded_proposals, feature_batch,
                                            proposal_bank, support_key)
from prism.v2.relational_dynamics import generate_paths,load_model
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_joint_retention as base
from scripts import v2_benchmark_atlas_multitask as joint
from scripts import v2_benchmark_atlas_second_add as second
from scripts import v2_benchmark_atlas_space_time as spacetime
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_train_progressive_projector as trainer

OUT=base.BASE/"atlas_open_relational_projector_v2"
FOLDS=base.BASE/"atlas_relational_dynamics_v1"/"folds"
DRAWS=32
CODE=Path(__file__).resolve()


def digest(path):
    return coverage._digest(path)


def writez(path,record):
    temp=path.with_name(path.name+".tmp")
    with gzip.GzipFile(str(temp),"wb",mtime=0) as file:
        file.write(json.dumps(record,separators=(",",":"),allow_nan=False).encode())
    temp.replace(path)


def node_id(c):
    return sha256(repr(c.node).encode()).hexdigest()[:24]


def parents():
    paths=[CODE,Path(trainer.__file__),base.DEST/"config.json",base.BASE/"atlas_multitask_protocol_v1.coverage.json",
          base.BASE/"atlas_multitask_protocol_v1.config.json",controls.FROZEN_CONFIG,controls.FROZEN_RAW,
          FOLDS/"config.json",FOLDS/"audit.json",*(FOLDS/f"fold_{i}.json" for i in range(5))]
    for p in ("prism/v2/progressive_projector.py","prism/v2/relational_dynamics.py","prism/v2/query_projector.py",
              "prism/v2/operators.py","prism/v2/labels.py","scripts/v2_benchmark_atlas_context.py"):
        paths.append(coverage.ROOT/p)
    return {str(p.resolve().relative_to(coverage.ROOT)):digest(p) for p in paths}


def freeze():
    OUT.mkdir(exist_ok=True)
    if (OUT/"config.json").exists():
        raise FileExistsError(OUT)
    fold=base.read(FOLDS/"config.json")
    previous=base.read(base.DEST/"config.json")
    if fold["folds_by_cluster"]!=previous["folds"] or base.read(FOLDS/"audit.json")["failures"]:
        raise ValueError("external-fold relational weights were not independently verified")
    coverage._write(OUT/"config.json",dict(schema="prism-atlas-open-relational-physical-critic-v2",parents=parents(),
        code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),training_cluster_folds=previous["folds"],
        stages="stage one binds the original DSL and compiles graph- and target-derived candidates; for each accepted auxiliary, stage two re-expands the graph around its selected support and excludes overlapping auxiliaries",
        action_cap="up to two compiled candidates per operator per stage: first physical template and first distinct graph-derived/newly induced candidate (otherwise first alternative); record entire supplied, retained and omitted counts",
        outcomes="30 original R1 only, 229 common origins, 687 scheduled task windows. Exact native physical target and every scoped graph action, including target-only STOP. No confirmation or development trajectories read.",
        dynamics="one independent interacting kernel trained on 24 of 30 R1 per fold. Never apply a kernel that trained on the measured target cluster. All five share fixed recipe and training seed 20261231.",
        conditional="six target-sin/cos or four linear encoded state-budget scalars, chronological W=21 at .1 ns. Single accepted variable H=2 both channels, two accepted H=2/1/1. Input/outputs in native physical units.",
        samples_per_seed=DRAWS,grid_ns=.1,forecast_ns=5,
        sampling="three preregistered task seeds, 32 free paths per seed and candidate. SHA256 seed per window/physical node/registered seed. Target innovations common across all actions, existing auxiliary innovations identical when adding another variable.",
        fit="same stage-specific pooled physical ridge and minimum 3 labeled independent clusters per task/operator support pattern. Family scale is equal-cluster R1 target-only loss under current dynamics.",
        calibration="nested critic folds on frozen OOF dynamic outcomes, equal task/cluster/origin and balanced alternatives by origin. Use predeclared margin grid from previous training with target-only tie handling; retain calibrated, raw gain>0, static-only fitted policy, R1 by-family fixed operator strategy and registered R1 oracle versus leave-one-MC-seed-out oracle.",
        controls="static-only gain critic retains task, candidate and previous-program static geometry but suppresses all W-motion columns. Topology-conditioned fixed first-template baseline and target-only scored on the identical outcomes.",
        seed_held="For each of three MC seeds choose a full program using observed future and the OTHER two seeds, score using held seed, then rotate. Diagnostic only.",
        native_replay="first two eligible R1 clusters in each frozen fold, first available common origin, all their three families. Rebind candidate programs to independent raw 21 frames then draw paths before reading truth; compare decisions and scores.",
        workers=8,scope="development and confirmation are kept out of new policy fitting and threshold decisions"))


def graph(q,reference,prefix):
    bank=proposal_bank(q.task,reference,prefix)
    first=bounded_proposals(bank,(),2)
    rules={"target":()}
    raw={"target":dict(total=len(bank),selected=len(first),new_compiled=sum(c.name in ("local_bend","regional_span","regional_contact") for c in first))}
    library={node_id(c):c for c in first}
    for a in first:
        aid=node_id(a)
        rules[aid]=(a,)
        follow=proposal_bank(q.task,reference,prefix,(a,))
        bounded=bounded_proposals(follow,bank,2)
        raw[aid]=dict(total=len(follow),selected=len(bounded),new_compiled=sum(b.node not in {c.node for c in bank} for b in bounded))
        for b in bounded:
            bid=node_id(b)
            library.setdefault(bid,b)
            rules[aid+"+"+bid]=(a,b)
    return rules,library,raw


def noises(ids,desc,seeds):
    arrays=[]
    for row in ids:
        key=controls._window_key(row)
        ary=[]
        for s in seeds:
            entropy=int.from_bytes(sha256(json.dumps([key,desc,s]).encode()).digest()[:16],"little")
            ary.append(np.random.default_rng(entropy).normal(size=(DRAWS,50)))
        arrays.append(np.concatenate(ary,axis=0))
    return np.stack(arrays)


def examine(q,shared,native,model,protocol,*,replay_origin=None):
    source=shared.projected
    starts=np.asarray(q.starts if replay_origin is None else [replay_origin])
    offsets=starts[:,None]-20+np.arange(21) if replay_origin is None else np.arange(21)[None]
    ids=spacetime.batch_ids(source,replace(q,starts=tuple(map(int,starts))))
    reference=source.reference
    observations=replace(native,xyz_nm=native.xyz_nm[offsets[0]])
    rules,library,coverage_stats=graph(q,reference,observations)
    # Read only the union of legal initialization samples for auxiliary geometry, then address each inference row by its own prefix.
    unique,inverse=np.unique(offsets,return_inverse=True)
    inverse=inverse.reshape(offsets.shape)
    legal=replace(native,xyz_nm=native.xyz_nm[unique])
    vals={k:execute(c.node,legal)[inverse] for k,c in library.items()}
    vals["target"]=q.target[offsets]
    kinds={"target":q.task.observable.op}|{k:c.node.op for k,c in library.items()}
    refs={"target":float(execute(q.task.observable,reference)[0])}|{k:c.reference_value for k,c in library.items()}
    seeds=joint.seeds_and_blocks(q.family,protocol)[0]
    noise={k:noises(ids,k,seeds) for k in vals}
    count=len(starts)
    rows=[dict(identity=row,features=[],seed_scores={},probes={},loss={},coverage=coverage_stats) for row in ids]
    for name,aux in rules.items():
        if not aux:
            continue
        current="target" if len(aux)==1 else node_id(aux[0])
        new=aux[-1];key=node_id(new)
        f=feature_batch(q.task,reference,q.bound.atom_indices,aux[:-1],new,vals["target"],vals[key],
                        vals[current] if len(aux)==2 else None)
        for r,x in zip(rows,f):
            r["features"].append(dict(stage=len(aux)-1,source=current,destination=name,
                 signature=support_key(q.task,aux[:-1],new),features=x.tolist()))
    batches=defaultdict(list)
    for rid,aux in rules.items():
        names=("target",*(node_id(c) for c in aux))
        hs=allocate_history(q.task,aux,observed_frames=21,state_budget=base.CAP[q.family])
        batches[tuple(kinds[n] for n in names),hs].append((rid,names))
    # Remaining code receives only measured initialization state and precomputed innovations.
    pending={}
    for (types,hs),routes in batches.items():
        # Limit scratch space when one query schedules many common origins.
        per=max(1,20//count)
        for at in range(0,len(routes),per):
            chunk=routes[at:at+per]
            histories=[np.concatenate([vals[n[j]][:,-h:] for _,n in chunk]) for j,h in enumerate(hs)]
            references=[np.repeat([refs[n[j]] for _,n in chunk],count) for j in range(len(hs))]
            normal=np.stack([np.concatenate([noise[n[j]] for _,n in chunk]) for j in range(len(hs))],axis=-1)
            paths=generate_paths(model,types,histories,references,innovations=normal)[...,0]
            for k,(name,_) in enumerate(chunk):
                pending[name]=np.ascontiguousarray(paths[k*count:(k+1)*count])
    info=dict(available=coverage_stats,programs={i:dict(name=c.name,atoms=c.atoms,operator=c.node.op,reference=c.reference_value)
                for i,c in library.items()})
    return rows,pending,info


def score(q,rows,paths,labels):
    for name,p in paths.items():
        parts=np.stack([trial.score_ensembles(q.task,q.family,p[:,None,j*DRAWS:(j+1)*DRAWS],labels)[:,0] for j in range(3)],axis=1)
        for i,r in enumerate(rows):
            r["seed_scores"][name]=parts[i].tolist()
            r["loss"][name]=float(parts[i].mean())
            r["probes"][name]=p[i,[0,DRAWS,2*DRAWS]][:,[0,24,49]].tolist()
    for r in rows:
        for e in r["features"]:
            e["raw_gain"]=r["loss"][e["source"]]-r["loss"][e["destination"]]


def case_job(arg):
    source,fold,config_sha=arg
    root,meta,original,protocol,reg=source
    path=OUT/"jobs"/(meta["system"]+".json.gz")
    if path.is_file():
        j=second.read_gzip(path)
        if j["config_sha256"]!=config_sha or j["fold"]!=fold or j["cluster"]!=meta["cluster"]:
            raise ValueError("archived worker receipt belongs to different source or fold")
        return meta["cluster"],len(j["rows"])
    tick=perf_counter()
    ckpt=FOLDS/f"fold_{fold}.json"
    saved=base.read(ckpt)
    if meta["cluster"] not in saved["held_clusters"] or meta["cluster"] in saved["fit_clusters"] or len(saved["fit_clusters"])!=24:
        raise ValueError("trajectory cluster was not excluded from transition training")
    model=load_model(ckpt)
    shared,native=base.projected_case(source)
    rows,layouts=[],{}
    for q in joint.batches(shared):
        block,paths,layout=examine(q,shared,native,model,protocol)
        score(q,block,paths,joint.labels_for(q))
        for r in block:
            r["fold"]=fold
        layouts[q.task.id]=layout
        rows.extend(block)
    writez(path,dict(config_sha256=config_sha,cluster=meta["cluster"],system=meta["system"],fold=fold,
             model_sha256=digest(ckpt),source_tag=meta["xtc_stat"],query_layouts=layouts,
             cohort_layout=joint.case_layout(shared),rows=rows,seconds=perf_counter()-tick))
    return meta["cluster"],len(rows)


def measure():
    cfg=base.read(OUT/"config.json")
    if cfg["parents"]!=parents():
        raise ValueError("registered source or fold weights changed")
    (OUT/"jobs").mkdir(exist_ok=True)
    args=[(s,cfg["training_cluster_folds"][s[1]["cluster"]],digest(OUT/"config.json")) for s in trainer.training_sources(cfg)]
    with ProcessPoolExecutor(max_workers=cfg["workers"]) as pool:
        for c,n in pool.map(case_job,args):
            print(c,n,flush=True)


def versioned(model,thresholds=None):
    return dict(model,schema=2,proposal_limit=2,thresholds=model["thresholds"] if thresholds is None else thresholds)


def static_rows(rows):
    result=[]
    for r in rows:
        entries=[]
        for e in r["features"]:
            x=np.asarray(e["features"])*0.
            x[:18]=e["features"][:18]
            x[26:30]=e["features"][26:30]
            entries.append(dict(e,features=x.tolist()))
        result.append(dict(r,features=entries))
    return result


def fixed_templates(records,scales):
    fixed={}
    for f in base.FAMILIES:
        group=[r for r in records if r["identity"]["family"]==f]
        w=trainer.weights(group)
        losses={}
        for op in ("STOP","distance","angle","soft_contact"):
            a=[next((e["destination"] for e in r["features"] if e["stage"]==0 and e["signature"].split("|")[-1].startswith(op+"/")),"target")
               for r in group]
            losses[op]=float(np.average([r["loss"][k]/scales[f] for r,k in zip(group,a)],weights=w))
        fixed[f]=min(losses,key=losses.get)
    return fixed


def oracle(record):
    result=[]
    for held in range(3):
        scores=record["seed_scores"]
        train={a:float(np.mean([v[j] for j in range(3) if j!=held])) for a,v in scores.items()}
        best=min(train,key=train.get)
        singles=[a for a in train if "+" not in a]
        one=min(singles,key=train.get)
        nexts=[one,*[a for a in train if a.startswith(one+"+")]]
        greedy=min(nexts,key=train.get)
        result.append(dict(held=held,best=best,greedy=greedy,single=one,held_score={a:scores[k][held] for a,k in
                              (("joint",best),("greedy",greedy),("single",one),("stop","target"))}))
    return result


def train():
    cfg=base.read(OUT/"config.json")
    if cfg["parents"]!=parents() or (OUT/"fit.json").exists():
        raise ValueError("changed registered context or existing checkpoint")
    jobs=[second.read_gzip(f) for f in sorted((OUT/"jobs").glob("*.json.gz"))]
    rows=[r for j in jobs for r in j["rows"]]
    if len(jobs)!=30 or len({j["cluster"] for j in jobs})!=30 or len(rows)!=687:
        raise ValueError("all original clusters and scheduled development-training tasks are required")
    if any(j["config_sha256"]!=digest(OUT/"config.json") for j in jobs):
        raise ValueError("job registration mismatch")
    scales={}
    for f in base.FAMILIES:
        subset=[r for r in rows if r["identity"]["family"]==f]
        scales[f]=max(float(np.average([r["loss"]["target"] for r in subset],weights=trainer.weights(subset))),1e-12)
    for r in rows:
        for e in r["features"]:
            e["gain"]=e["raw_gain"]/scales[r["identity"]["family"]]
    tick=perf_counter()
    fixed=fixed_templates(rows,scales)
    policy,grid=trainer.fit_policy(rows,scales)
    flat=static_rows(rows)
    geometry,static_grid=trainer.fit_policy(flat,scales)
    fold_models={}
    held_records=[]
    for f in range(5):
        ref,held=[r for r in rows if r["fold"]!=f],[r for r in rows if r["fold"]==f]
        sref,sheld=[r for r in flat if r["fold"]!=f],[r for r in flat if r["fold"]==f]
        fitted,_=trainer.fit_policy(ref,scales)
        stat,_=trainer.fit_policy(sref,scales)
        local_fixed=fixed_templates(ref,scales)
        fold_models[str(f)]=dict(policy=versioned(fitted),raw_policy=versioned(fitted,[0.,0.]),static_policy=versioned(stat),
                                  fixed=local_fixed)
        for (r,gains),(_,sgains) in zip(trainer.predict(held,fitted),trainer.predict(sheld,stat),strict=True):
            op=local_fixed[r["identity"]["family"]]
            simple=next((e["destination"] for e in r["features"] if e["stage"]==0 and
                        e["signature"].split("|")[-1].startswith(op+"/")),"target")
            choices=dict(calibrated=trainer.route(gains,fitted["thresholds"])[0],raw=trainer.route(gains,[0.,0.])[0],
                static=trainer.route(sgains,stat["thresholds"])[0],target="target",fixed=simple)
            oracle_paths=oracle(r)
            held_records.append(dict(identity=r["identity"],fold=f,choices=choices,oracle=oracle_paths,
                scores={a:r["loss"][k] for a,k in choices.items()}|{
                        "oracle_held_seed_"+a:float(np.mean([v["held_score"][a] for v in oracle_paths])) for a in ("joint","greedy","single","stop")}))
    fit=dict(config_sha256=digest(OUT/"config.json"),policy=versioned(policy),raw_policy=versioned(policy,[0.,0.]),
        static_policy=versioned(geometry),fold_policies={k:v["policy"] for k,v in fold_models.items()},fold_controls=fold_models,
        fixed_template=fixed,calibration_grid=grid,static_calibration_grid=static_grid,loss_scales=scales,
        job_sha256={f.name:digest(f) for f in sorted((OUT/"jobs").glob("*.json.gz"))},kernel_seed=20261231,
        worker_seconds=sum(j["seconds"] for j in jobs),critic_fit_seconds=perf_counter()-tick)
    coverage._write(OUT/"fit.json",fit)
    writez(OUT/"r1_critic_oof.json.gz",held_records)
    stats={}
    for family in base.FAMILIES:
        subset=[r for r in held_records if r["identity"]["family"]==family]
        clusters=sorted({r["identity"]["cluster"] for r in subset})
        draws=np.random.default_rng(controls.BOOTSTRAP_SEED).integers(len(clusters),size=(5000,len(clusters)))
        means={a:np.asarray([np.mean([r["scores"][a] for r in subset if r["identity"]["cluster"]==c]) for c in clusters])
               for a in subset[0]["scores"]}
        delta={}
        for a in ("calibrated","raw","static","fixed","oracle_held_seed_joint","oracle_held_seed_greedy","oracle_held_seed_single"):
            diff=means[a]-means["target"]
            delta[a]=dict(mean=float(diff.mean()),ci95=np.quantile(diff[draws].mean(axis=1),[.025,.975]).tolist())
        stats[family]=dict(windows=len(subset),clusters=len(clusters),means={a:float(v.mean()) for a,v in means.items()},
                versus_target=delta,chosen_adds={a:dict(Counter(0 if r["choices"][a]=="target" else 1+r["choices"][a].count("+")
                                   for r in subset)) for a in subset[0]["choices"]})
    coverage._write(OUT/"summary.json",dict(fit_sha256=digest(OUT/"fit.json"),rows=len(rows),origins=229,registered_sources=30,
        actionable_clusters=len({r["identity"]["cluster"] for r in rows}),physical_actions=sum(len(r["seed_scores"]) for r in rows),
        recorded_action_gains=sum(len(r["features"]) for r in rows),distinct_stage1_signatures=sorted({e["signature"] for r in rows for e in r["features"] if e["stage"]==0}),
        distinct_stage2_signatures=sorted({e["signature"] for r in rows for e in r["features"] if e["stage"]==1}),stats=stats,
        trajectory_seeds=3,trajectories_per_seed=DRAWS,physical_leads=50,failures=[]))
    print("Trained open relational policy, cutoffs",policy["thresholds"],"static",geometry["thresholds"],flush=True)


def replay():
    cfg=base.read(OUT/"config.json")
    if cfg["parents"]!=parents():
        raise ValueError("frozen source mismatch")
    fit=base.read(OUT/"fit.json")
    samples=defaultdict(list)
    for source in sorted(trainer.training_sources(cfg),key=lambda s:s[1]["cluster"]):
        root,c,a,protocol,reg=source
        f=cfg["training_cluster_folds"][c["cluster"]]
        wins=[w for w in reg["risk"] if w["tasks"]]
        if wins and len(samples[f])<2:
            samples[f].append((source,wins[0]))
    checks=[]
    for f,fold_sites in sorted(samples.items()):
        model=load_model(FOLDS/f"fold_{f}.json")
        policy=ProgressiveProjector.from_state(fit["fold_controls"][str(f)]["raw_policy"])
        for source,window in fold_sites:
            root,c,_,protocol,reg=source
            o=window["origin"]
            prior=second.read_gzip(OUT/"jobs"/(c["system"]+".json.gz"))
            original={r["identity"]["family"]:r for r in prior["rows"] if r["identity"]["origin"]==o}
            shared,replica,observed,stride=joint.rebuild_prefix(root,c,reg,window,protocol,prior["cohort_layout"])
            pending=[]
            for q in shared.projected.queries:
                if q.task.id not in window["tasks"].values():
                    continue
                rows,paths,layout=examine(q,shared,observed,model,protocol,replay_origin=o)
                res=policy.project(q.task,shared.projected.reference,observed,state_budget=base.CAP[q.family])
                chosen="+".join(node_id(v) for v in res.auxiliaries) or "target"
                if chosen not in paths:
                    raise ValueError("public API proposed an action outside the training contract")
                record=original[q.family]
                state=fit["fold_controls"][str(f)]["raw_policy"]
                _,gains=trainer.predict([record],state)[0]
                if trainer.route(gains,[0.,0.])[0]!=chosen:
                    raise ValueError("stored feature-only policy and public deployment differ")
                pending.append((q,rows,paths,chosen,res,record))
            future=atlas.build_structure(replica,np.arange(o+1,o+51)*stride)
            if coverage._tag(replica.path)!=c["xtc_stat"]:
                raise ValueError("R1 source changed during independent native replay")
            for q,rows,paths,chosen,res,record in pending:
                label=label_future(q.task,np.r_[q.target,execute(q.task.observable,future)],20)
                score(q,rows,paths,[label])
                fresh=rows[0]
                if set(fresh["seed_scores"])!=set(record["seed_scores"]):
                    raise ValueError("independently reconstructed graph differs")
                error=max(float(np.max(np.abs(np.asarray(fresh["seed_scores"][a])-record["seed_scores"][a]))) for a in paths)
                path_error=max(float(np.max(np.abs(np.asarray(fresh["probes"][a])-record["probes"][a]))) for a in paths)
                if max(error,path_error)>1e-10:
                    raise ValueError(f"native replay discrepancy {error}, {path_error}")
                checks.append(dict(system=c["system"],fold=f,family=q.family,origin=o,actions=len(paths),chosen=chosen,
                    retained_frames=res.retained_frames,persistent_scalars=res.state_scalars,
                    trace=res.trace,max_score_error=error,max_trajectory_probe_error=path_error))
    coverage._write(OUT/"replay.json",dict(model_sha256=digest(OUT/"fit.json"),summary_sha256=digest(OUT/"summary.json"),
        checks=checks,failures=[]))
    print("Independent raw R1 prefixes",sum(len(v) for v in samples.values()),"task replays",len(checks),flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","measure","train","replay"))
    args=parser.parse_args()
    {"freeze":freeze,"measure":measure,"train":train,"replay":replay}[args.stage]()
