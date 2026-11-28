"""Measure per-variable H alternatives on a fixed physical program and train a prefix-conditioned history allocator."""
from argparse import ArgumentParser,Namespace
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import gzip
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib

import numpy as np

from prism.v2 import atlas
from prism.v2.conditional_history import ConditionalHistoryPolicy,history_options,history_feature_batch,scope,widths
from prism.v2.context_projector import GainRanker
from prism.v2.labels import label_future
from prism.v2.operators import execute
from prism.v2.progressive_projector import ProgressiveProjector,bounded_proposals,proposal_bank
from prism.v2.relational_dynamics import load_model,generate_paths
from scripts import v2_benchmark_atlas_joint_retention as base
from scripts import v2_benchmark_atlas_multitask as joint
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_second_add as second
from scripts import v2_benchmark_atlas_space_time as spacetime
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_train_open_relational_projector as graphfit
from scripts import v2_train_progressive_projector as old

OUT=base.BASE/"atlas_conditional_history_v1"
FULL=graphfit.FOLDS.parent/"seed_20261231.json"
MAP=graphfit.OUT/"fit.json"
ROLES=("target","static_single","static_pair","open_calibrated","open_raw")
MODES=("learned","raw","mapping_fixed","family_fixed","legacy","short","equal_learned","equal_fixed")
MARGINS=(0.,.005,.015,.03,.1,.3,1e9)
SCRIPT=Path(__file__).resolve()


def parents():
    paths=[SCRIPT,MAP,FULL,graphfit.FOLDS/"audit.json",*(graphfit.FOLDS/f"fold_{f}.json" for f in range(5)),
           base.BASE/"atlas_multitask_protocol_v1.config.json",base.BASE/"atlas_multitask_protocol_v1.coverage.json",
           controls.FROZEN_CONFIG,controls.FROZEN_RAW]
    for name in ("prism/v2/progressive_projector.py","prism/v2/conditional_history.py","prism/v2/relational_dynamics.py",
        "prism/v2/taskspec.py","prism/v2/query_projector.py","prism/v2/operators.py","prism/v2/labels.py"):
        paths.append(coverage.ROOT/name)
    return {str(p.resolve().relative_to(coverage.ROOT)):coverage._digest(p) for p in paths}


def freeze():
    OUT.mkdir(exist_ok=True)
    if (OUT/"config.json").exists():
        raise FileExistsError(OUT)
    folds=base.read(base.DEST/"config.json")["folds"]
    coverage._write(OUT/"config.json",dict(schema="prism-conditional-history-on-fixed-m-v1",parents=parents(),
        code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),training_cluster_folds=folds,
        counts=dict(train=229,validation_replica=226,validation_replica_3=240,validation_protein=496),
        W=21,stride_ns=.1,forecast_ns=5,cap=base.CAP,mapping_roles=ROLES,
        mapping="pure target, static task-relevant first program (T02 bend/T04 soft contact/T11 distance), same single plus first disjoint distinct-operator program, calibrated and raw positive-gain relational open selectors. Static pair fallback to singleton and missing singleton fallback to target, retaining full denominator. Every comparison keeps a given origin and selected M fixed. Merge duplicate M within each task-origin before fitting.",
        dynamics="R1 every origin uses cluster-excluded relational kernel + cluster-excluded open selector. Developer R2, R3, unseen protein use frozen full-R1 seed 20261231 kernel and full-R1 mapping policies. All parameters fit before dev scoring.",
        H="fixed original allocation, all-one, pure-target 2, and active-budget target/first/second auxiliary priority plus balanced auxiliaries; dedupe identical feasible tuples; record realized physical and encoded state costs. Equal-state comparison restricts to maximum realized state for each exact M.",
        route="R1-normalized gain vs same-M legacy from matched random trajectories, shared 60-feature ridge, equal family/cluster/origin then unique M and H. Strong R1-fixed baseline by task family and number of variables, or by family and ordered physical operand signatures. All inner utility scales and fixed baselines learned on their training complements. Prefix policy only changes fixed choice when predicted gain above R1 crossfit threshold.",
        margins=MARGINS,minimum_clusters_for_specific_M=3,rank_ridge=trial.GAIN_RIDGE,samples_per_seed=graphfit.DRAWS,
        seeds="same three frozen task seeds; each physical node retains its exact standardized innovations across history actions on the same M",
        primary="within open_raw M, learned-minus-R1_mapping_fixed, separated by track/family with equal-cluster bootstrap and exact-state sensitivity; other four M panels and H decisions retained. Global adaptive-H claim requires negative upper 95% bounds in all 3 unseen raw-M families and same direction on both replicas.",
        baselines=MODES,workers=8,independent_replay="first two sources with valid common windows in each development track; original single raw W, generate before future, verify all H alternatives and policy decision."))


def static_maps(q,reference,prefix):
    initial=proposal_bank(q.task,reference,prefix)
    candidates=bounded_proposals(initial,(),2)
    op={"T02":"angle","T04":"soft_contact","T11":"distance"}[q.family]
    a=next((v for v in candidates if v.node.op==op),None)
    if a is None:
        return (),()
    after=bounded_proposals(proposal_bank(q.task,reference,prefix,(a,)),initial,2)
    b=next((v for v in after if v.node.op!=a.node.op),None)
    return (a,),((a,b) if b is not None else (a,))


def histories(q,shared,native,model,policies,protocol,replay_origin=None):
    starts=np.asarray(q.starts if replay_origin is None else [replay_origin])
    ids=spacetime.batch_ids(shared.projected,replace(q,starts=tuple(map(int,starts))))
    indices=(starts[:,None]-20+np.arange(21)) if replay_origin is None else np.arange(21)[None]
    ref=shared.projected.reference
    allowed=replace(native,xyz_nm=native.xyz_nm[indices[0]])
    static_single,static_pair=static_maps(q,ref,allowed)
    cap=base.CAP[q.family]
    mapped=defaultdict(dict)
    candidates={}
    for i,frames in enumerate(indices):
        prefix=replace(native,xyz_nm=native.xyz_nm[frames])
        options=dict(target=(),static_single=static_single,static_pair=static_pair)
        for role,policy in policies.items():
            options[role]=policy.project(q.task,ref,prefix,state_budget=cap).auxiliaries
        for role,aux in options.items():
            k=tuple(graphfit.node_id(c) for c in aux)
            mapped[k].setdefault(i,[]).append(role)
            candidates.update(zip(k,aux,strict=True))
    xyz_idx,inv=np.unique(indices,return_inverse=True)
    legal=replace(native,xyz_nm=native.xyz_nm[xyz_idx])
    inverse=inv.reshape(indices.shape)
    values={k:execute(c.node,legal)[inverse] for k,c in candidates.items()}
    values["target"]=q.target[indices]
    refs={"target":float(execute(q.task.observable,ref)[0])}|{k:c.reference_value for k,c in candidates.items()}
    seeds=joint.seeds_and_blocks(q.family,protocol)[0]
    normals={k:graphfit.noises(ids,k,seeds) for k in values}
    outputs=[]
    for key,indices_roles in mapped.items():
        batch_ids=list(indices_roles)
        init=[values[k][batch_ids] for k in ("target",*key)]
        aux=tuple(candidates[k] for k in key)
        options=history_options(q.task,aux,21,cap)
        dims=widths(q.task,len(key))
        amounts={n:sum(a*b for a,b in zip(dims,hs,strict=True)) for n,hs in options.items()}
        types=[q.task.observable.op,*(c.node.op for c in aux)]
        features={n:history_feature_batch(q.task,aux,init,h,options["legacy"],cap) for n,h in options.items()}
        noise=np.stack([normals[k][batch_ids] for k in ("target",*key)],axis=-1)
        anchors=[refs[k] for k in ("target",*key)]
        paths={}
        for n,hs in options.items():
            state=[v[:,-h:] for v,h in zip(init,hs,strict=True)]
            p=generate_paths(model,types,state,anchors,innovations=noise)[...,0]
            paths[n]=np.ascontiguousarray(p)
        rows=[]
        for local,original in enumerate(batch_ids):
            rows.append(dict(identity=ids[original],roles=indices_roles[original],program=list(key),physical_kinds=types,
                detailed=scope(q.task,aux),broad=scope(q.task,aux,broad=True),options=options,
                amounts=amounts,equal_names=[n for n,v in amounts.items() if v==max(amounts.values())],features={n:z[local].tolist() for n,z in features.items()},
                costs=dict(cap=cap,target_atoms=len(q.bound.atom_indices),auxiliary_atoms=[c.atoms for c in aux]),
                loss={},seeded={},probe={}))
        outputs.append((batch_ids,rows,paths))
    return outputs


def score(q,outputs,labels):
    rows=[]
    for batch_ids,block,paths in outputs:
        truth=[labels[i] for i in batch_ids]
        for n,p in paths.items():
            draws=graphfit.DRAWS
            seeded=np.column_stack([trial.score_ensembles(q.task,q.family,p[:,None,i*draws:(i+1)*draws],truth)[:,0] for i in range(3)])
            for i,r in enumerate(block):
                r["loss"][n]=float(seeded[i].mean())
                r["seeded"][n]=seeded[i].tolist()
                r["probe"][n]=p[i,[0,draws,2*draws]][:,[0,24,49]].tolist()
        rows.extend(block)
    return rows


def case_job(args):
    source,fold,config_sha=args
    _,c,_,protocol,_=source
    training=c["track"]=="train"
    path=OUT/("train_jobs" if training else "development_jobs")/(c["track"]+"_"+c["system"]+".json.gz")
    if path.exists():
        j=second.read_gzip(path)
        if j["config_sha256"]!=config_sha or j["fold"]!=fold or j["cluster"]!=c["cluster"]:
            raise ValueError("archived cohort receipt changed")
        return len(j["rows"])
    tick=perf_counter()
    ck=graphfit.FOLDS/f"fold_{fold}.json" if training else FULL
    source_policy=base.read(MAP)
    if training:
        if c["cluster"] not in base.read(ck)["held_clusters"]:
            raise ValueError("R1 fold exclusion failed")
        source_policy=source_policy["fold_controls"][str(fold)]
    models={a:ProgressiveProjector.from_state(source_policy[key]) for a,key in
                  (("open_calibrated","policy"),("open_raw","raw_policy"))}
    model=load_model(ck)
    shared,native=base.projected_case(source)
    rows=[]
    for q in joint.batches(shared):
        output=histories(q,shared,native,model,models,protocol)
        rows.extend(score(q,output,joint.labels_for(q)))
    graphfit.writez(path,dict(config_sha256=config_sha,cluster=c["cluster"],system=c["system"],track=c["track"],
            fold=fold,kernel_sha256=coverage._digest(ck),layout=joint.case_layout(shared),rows=rows,worker_seconds=perf_counter()-tick))
    return len(rows)


def source_args(training,cfg):
    if training:
        return old.training_sources(cfg)
    cases,protocol,*_=joint.load_inputs(Namespace(**{k:base.BASE/n for k,n in base.STEMS.items()}))
    root=Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
    return [(root,c,a,protocol,r) for c,a,r in cases if c["track"]!="train"]


def measure(training):
    cfg=base.read(OUT/"config.json")
    if cfg["parents"]!=parents() or (not training and not (OUT/"fit.json").exists()):
        raise ValueError("frozen files changed or R1 H policies not finished")
    (OUT/("train_jobs" if training else "development_jobs")).mkdir(exist_ok=True)
    args=[(s,cfg["training_cluster_folds"].get(s[1]["cluster"]) if training else None,coverage._digest(OUT/"config.json"))
          for s in source_args(training,cfg)]
    with ProcessPoolExecutor(max_workers=cfg["workers"]) as pool:
        for i,n in enumerate(pool.map(case_job,args)):
            if (i+1)%10==0 or i+1==len(args):
                print("history sources",i+1,"of",len(args),flush=True)


def job_rows(directory):
    jobs=[second.read_gzip(f) for f in sorted((OUT/directory).glob("*.gz"))]
    return jobs,[dict(r,fold=j["fold"]) for j in jobs for r in j["rows"]]


def weights(rows):
    origins={}
    duplicates=Counter()
    for r in rows:
        tag=controls._window_key(r["identity"])
        duplicates[tag]+=1
        origins[tag]=(r["identity"]["family"],r["identity"]["cluster"])
    cells=Counter(origins.values())
    clusters=Counter(f for f,c in cells)
    return np.asarray([1./(duplicates[tag]*cells[origins[tag]]*clusters[origins[tag][0]]) for tag in
                        (controls._window_key(r["identity"]) for r in rows)])


def fixed_arms(rows,group_field,*,equal):
    groups=defaultdict(list)
    for r in rows:
        groups[r[group_field]].append(r)
    fixed={}
    for group,items in groups.items():
        wt=weights(items)
        names=tuple(dict.fromkeys(n for r in items for n in (r["equal_names"] if equal else r["loss"])))
        def value(name):
            z=[]
            for r in items:
                allowed=r["equal_names"] if equal else r["loss"]
                first="legacy" if "legacy" in allowed else next(iter(allowed))
                z.append(r["loss"][name] if name in allowed else r["loss"][first])
            return np.average(z,weights=wt)
        fixed[group]=min(names,key=value)
    return fixed


def fit(rows):
    scales={}
    for family in base.FAMILIES:
        targets=[r for r in rows if r["identity"]["family"]==family and not r["program"]]
        scales[family]=max(float(np.average([r["loss"]["legacy"] for r in targets],weights=weights(targets))),1e-12)
    support=defaultdict(set)
    for r in rows:
        support[r["detailed"]].add(r["identity"]["cluster"])
    supported=sorted(k for k,v in support.items() if len(v)>=3)
    features,gains,w=[],[],[]
    for r,weight in zip(rows,weights(rows),strict=True):
        if r["detailed"] not in supported:
            continue
        choices=[n for n in r["options"] if n!="legacy"]
        for n in choices:
            features.append(r["features"][n])
            gains.append((r["loss"]["legacy"]-r["loss"][n])/scales[r["identity"]["family"]])
            w.append(weight/len(choices))
    ranker=GainRanker.fit(np.asarray(features),np.asarray(gains),np.asarray(w),ridge=trial.GAIN_RIDGE)
    return dict(schema=1,fixed=fixed_arms(rows,"detailed",equal=False),family_fixed=fixed_arms(rows,"broad",equal=False),
           equal_fixed=fixed_arms(rows,"detailed",equal=True),equal_family_fixed=fixed_arms(rows,"broad",equal=True),
           supported=supported,threshold=0.,ranker=dict(mean=ranker.mean.tolist(),scale=ranker.scale.tolist(),
                              coef=ranker.coef.tolist(),intercept=ranker.intercept),normalization=scales,training_gains=len(gains))


def decision(p,r,mode):
    return p.decide(r["detailed"],r["broad"],r["options"],r["features"],mode=mode,equal_names=r["equal_names"])


def fit_policy(rows):
    state=fit(rows)
    decisions=[]
    groups=sorted({r["fold"] for r in rows})
    for f in groups:
        train=[r for r in rows if r["fold"]!=f]
        held=[r for r in rows if r["fold"]==f]
        local=ConditionalHistoryPolicy.from_state(fit(train))
        for r in held:
            raw,baseline,gain=decision(local,r,"raw")
            margin=gain.get(raw,0.)-gain.get(baseline,0.)
            decisions.append((r,raw,baseline,margin))
    w=weights([r for r,raw,fixed,margin in decisions])
    grid=[]
    for threshold in MARGINS:
        value=[]
        changes=0
        for r,action,baseline,margin in decisions:
            chosen=action if margin>threshold else baseline
            changes+=chosen!=baseline
            value.append(r["loss"][chosen]/state["normalization"][r["identity"]["family"]])
        grid.append(dict(threshold=threshold,risk=float(np.average(value,weights=w)),changes=changes))
    winner=min(grid,key=lambda x:(x["risk"],x["changes"],-x["threshold"]))
    state["threshold"]=winner["threshold"]
    return state,grid


def train():
    cfg=base.read(OUT/"config.json")
    if cfg["parents"]!=parents() or (OUT/"fit.json").exists():
        raise ValueError("existing R1 checkpoint or changed protocol")
    jobs,rows=job_rows("train_jobs")
    if len(jobs)!=30 or len({controls._window_key(r["identity"]) for r in rows})!=3*cfg["counts"]["train"]:
        raise ValueError("incomplete training support")
    tick=perf_counter()
    state,grid=fit_policy(rows)
    nested={}
    oof=[]
    for f in range(5):
        train=[r for r in rows if r["fold"]!=f]
        test=[r for r in rows if r["fold"]==f]
        nested[str(f)],_=fit_policy(train)
        pol=ConditionalHistoryPolicy.from_state(nested[str(f)])
        for r in test:
            choices={a:decision(pol,r,a)[0] for a in MODES}
            oof.append(dict(identity=r["identity"],roles=r["roles"],program=r["program"],choices=choices,
                            loss={a:r["loss"][k] for a,k in choices.items()}))
    coverage._write(OUT/"fit.json",dict(config_sha256=coverage._digest(OUT/"config.json"),policy=state,fold_policies=nested,
        crossfit_grid=grid,jobs_sha256={p.name:coverage._digest(p) for p in (OUT/"train_jobs").glob("*.gz")},
        unique_origin_m=len(rows),registered_task_origins=687,fit_and_nested_seconds=perf_counter()-tick,
        source_worker_seconds=sum(j["worker_seconds"] for j in jobs)))
    graphfit.writez(OUT/"r1_critic_oof.json.gz",oof)
    print("History policy ready; training M/origins",len(rows),"margin",state["threshold"],flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","measure_train","train","measure_development"))
    args=parser.parse_args()
    {"freeze":freeze,"measure_train":lambda:measure(True),"train":train,
     "measure_development":lambda:measure(False)}[args.stage]()
