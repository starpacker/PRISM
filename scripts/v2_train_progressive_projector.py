"""Fit physical action-specific ADD/STOP gains from R1 fold-excluded native rollouts."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib

import numpy as np

from prism.v2.context_projector import GainRanker
from prism.v2.progressive_projector import ProgressiveProjector, candidate_signature, feature_batch, support_key
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_joint_retention as base
from scripts import v2_benchmark_atlas_multitask as joint
from scripts import v2_benchmark_atlas_second_add as second
from scripts import v2_benchmark_atlas_space_time as spacetime
from scripts import v2_benchmark_task_coverage as coverage

DEST=base.BASE/"atlas_open_progressive_v1"
GRID=(0.,.01,.03,.1,.3,1.,1e9)
MIN_CLUSTERS=3
ROOT=coverage.ROOT
SCRIPT=Path(__file__).resolve()


def parents():
    paths=[base.BASE/"atlas_multitask_protocol_v1.config.json",base.BASE/"atlas_multitask_protocol_v1.coverage.json",
        controls.FROZEN_CONFIG,controls.FROZEN_RAW,base.DEST/"config.json",base.DEST/"fit.json",base.DEST/"oof.json.gz",
        second.DEST/"config.json",second.DEST/"fit.json",second.DEST/"oof.json.gz",SCRIPT,
        ROOT/"prism/v2/progressive_projector.py",ROOT/"prism/v2/query_projector.py",ROOT/"prism/v2/operators.py"]
    return {str(p.resolve().relative_to(ROOT)):coverage._digest(p) for p in paths}


def freeze():
    DEST.mkdir(exist_ok=True)
    path=DEST/"config.json"
    if path.exists():
        raise FileExistsError(path)
    source=base.read(base.DEST/"config.json")
    coverage._write(path,dict(schema="prism-open-progressive-physical-r1-v1",code_commit=subprocess.check_output(
        ["git","rev-parse","HEAD"],text=True).strip(),parents=parents(),training_cluster_folds=source["folds"],
        expected_training_origins=229,expected_training_tasks=687,training_only="30 ATLAS R1 clusters; no development or confirmation outcome",
        tasks=["T02 registered signed angular path","T04 registered contact passage","T11 registered gyration first passage"],
        training_labels="real path scores under fold-excluded dynamics, three seeds. First ADD gain relative to target_long versus singleton H2, second ADD relative to currently accepted singleton vs joint two-auxiliary ragged state. All states use exactly 6 or 4 encoded scalars.",
        proposals="compile directly from task target and static topology; add region graphs around task then newly accepted support. Only task/previous/candidate operator and point-vs-group patterns observed on at least 3 independent training clusters are scored. New exact atom supports within a trained physical pattern extrapolate.",
        fitting="pooled weighted ridge by stage. Equal family, cluster within family, origin within cluster and eligible action within origin. Per-family loss normalized by R1 target_1 loss from the parent fit.",
        features="target operator and prediction, operand topology geometry, physical prefix variation and correlation, incumbent-to-candidate geometry and dynamics. No sequence IDs, absolute residue numbers, registry names, future inputs or encoded choices.",
        ridge=trial.GAIN_RIDGE,minimum_support_clusters=MIN_CLUSTERS,decision_grid=GRID,
        calibration="Select two nonnegative gain thresholds by R1 fold-excluded critic predictions. Primary decision minimizes equal-family/cluster risk on labelled registered actions; exact ties prefer fewer ADDs then higher cutoffs. Report raw zero-margin and target-only. Fold checkpoints use nested training-only critic prediction folds for threshold selection.",
        deployments="deployment API accepts only original TaskSpec, static reference, observed prefix and budget; region binding and features can change after a physical ADD, legal STOP at both stages",
        caveat="fold calibration treats previously archived OOF utilities as fixed labels; confirmatory and end-to-end development generalization require independent native outcomes"))


def training_sources(cfg):
    registration=base.read(base.BASE/"atlas_multitask_protocol_v1.coverage.json")["rows"]
    protocol=base.read(base.BASE/"atlas_multitask_protocol_v1.config.json")["t11_protocol"]
    index={(r["record"]["system"],r["record"]["replica"]):r for r in registration if r["record"]["track"]=="train"}
    co=base.read(controls.FROZEN_CONFIG)["cases"]
    raw=base.read(controls.FROZEN_RAW)["rows"]
    root=Path(tomllib.loads((ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
    rows=[(root,c,a,protocol,index[c["system"],c["replica"]]) for c,a in zip(co,raw,strict=True) if c["track"]=="train"]
    if len(rows)!=30 or {x[1]["cluster"] for x in rows}!=set(cfg["training_cluster_folds"]):
        raise ValueError("training must use exactly the thirty frozen R1 clusters")
    return rows


def examples(shared,one,two,scales,folds):
    bank=base.indices(shared)
    out=[]
    for q in joint.batches(shared):
        ids=spacetime.batch_ids(shared.projected,q)
        offsets=np.asarray(q.starts)[:,None]-20+np.arange(21)
        target=q.target[offsets]
        context=q.context[offsets]
        cas=[dict(identity=identity,fold=folds[identity["cluster"]],loss={},features=[]) for identity in ids]
        for channel,i in bank.items():
            c=shared.bank[i]
            x=feature_batch(q.task,shared.projected.reference,q.bound.atom_indices,(),c,target,context[...,i])
            for j,record in enumerate(cas):
                key=controls._window_key(ids[j])
                previous=one[key]
                if previous["held_fold"]!=record["fold"] or two[key]["held_fold"]!=record["fold"]:
                    raise ValueError("training outcome came from a different held fold")
                loss=record["loss"]
                loss["target"]=float(np.mean(previous["action_scores"]["target_long"]))
                loss[channel]=float(np.mean(previous["action_scores"][channel+"_2"]))
                record["features"].append(dict(stage=0,source="target",destination=channel,
                     signature=support_key(q.task,(),c),features=x[j].tolist(),gain=(loss["target"]-loss[channel])/scales[q.family]))
        for name,(ca,cb,_) in second.pair_programs(q,shared)[0].items():
            left,right=name.split("+")
            for source,destination,a,b in ((left,right,ca,cb),(right,left,cb,ca)):
                x=feature_batch(q.task,shared.projected.reference,q.bound.atom_indices,(a,),b,target,
                                context[...,bank[destination]],context[...,bank[source]])
                for j,rec in enumerate(cas):
                    available=two[controls._window_key(ids[j])]["scores"]
                    if name not in available:
                        continue
                    rec["loss"][name]=float(np.mean(available[name]))
                    rec["features"].append(dict(stage=1,source=source,destination=name,signature=support_key(q.task,(a,),b),
                            features=x[j].tolist(),gain=(rec["loss"][source]-rec["loss"][name])/scales[q.family]))
        out.extend(cas)
    return out


def collect(cfg):
    one={controls._window_key(r):r for r in second.read_gzip(base.DEST/"oof.json.gz")}
    two={controls._window_key(r):r for r in second.read_gzip(second.DEST/"oof.json.gz")}
    scales=base.read(base.DEST/"fit.json")["selector"]["scales"]
    records=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for shared,_ in pool.map(joint.project_case,training_sources(cfg)):
            records.extend(examples(shared,one,two,scales,cfg["training_cluster_folds"]))
    if set(one)!=set(two) or set(one)!={controls._window_key(r["identity"]) for r in records} or len(records)!=687:
        raise ValueError("incomplete training labels")
    return records,scales


def weights(records):
    cells=Counter((r["identity"]["family"],r["identity"]["cluster"]) for r in records)
    families=Counter(f for f,c in cells)
    return np.asarray([1/(cells[(r["identity"]["family"],r["identity"]["cluster"])]*families[r["identity"]["family"]])
                       for r in records])


def fit(records):
    counts=defaultdict(set)
    for r in records:
        for entry in r["features"]:
            counts[entry["signature"]].add(r["identity"]["cluster"])
    support={k:len(v) for k,v in counts.items() if len(v)>=MIN_CLUSTERS}
    models={}
    w=weights(records)
    for stage in range(2):
        xx,yy,ww=[],[],[]
        for r,weight in zip(records,w,strict=True):
            supported=[a for a in r["features"] if a["stage"]==stage and a["signature"] in support]
            for a in supported:
                xx.append(a["features"])
                yy.append(a["gain"])
                ww.append(weight/len(supported))
        if xx:
            model=GainRanker.fit(np.asarray(xx),np.asarray(yy),np.asarray(ww),ridge=trial.GAIN_RIDGE)
            models[str(stage)]=dict(mean=model.mean.tolist(),scale=model.scale.tolist(),coef=model.coef.tolist(),
                intercept=model.intercept,observations=len(xx))
    return dict(schema=1,models=models,support=support,thresholds=[0.,0.])


def predict(records,saved):
    policy=ProgressiveProjector.from_state(saved)
    out=[]
    for r in records:
        gain={}
        for a in r["features"]:
            if a["signature"] in policy.support and a["stage"] in policy.models:
                x=np.asarray(a["features"])[None]
                gain[a["source"],a["destination"]]=float(policy.models[a["stage"]].predict(x)[0])
        out.append((r,gain))
    return out


def route(gains,thresholds):
    current="target"
    accepted=[]
    for margin in thresholds:
        options={d:g for (s,d),g in gains.items() if s==current}
        if not options:
            break
        best=max(options,key=options.get)
        if options[best]<=margin:
            break
        accepted.append(best)
        current=best
    return current,accepted


def calibrated(records,scales):
    wr=weights([r for r,g in records])
    result=[]
    for first in GRID:
        for second_margin in GRID:
            losses=[]
            count=0
            for r,g in records:
                action,accepted=route(g,(first,second_margin))
                losses.append(r["loss"][action]/scales[r["identity"]["family"]])
                count+=len(accepted)
            result.append(dict(thresholds=[first,second_margin],balanced_normalized_loss=float(np.average(losses,weights=wr)),
                               total_adds=count))
    best=min(result,key=lambda x:(x["balanced_normalized_loss"],x["total_adds"],-x["thresholds"][0],-x["thresholds"][1]))
    return best["thresholds"],result


def fit_policy(records,scales):
    saved=fit(records)
    held=[]
    for f in sorted({r["fold"] for r in records}):
        other=fit([r for r in records if r["fold"]!=f])
        held.extend(predict([r for r in records if r["fold"]==f],other))
    saved["thresholds"],grid=calibrated(held,scales)
    return saved,grid


def train():
    cfg=base.read(DEST/"config.json")
    if cfg["parents"]!=parents() or (DEST/"fit.json").exists():
        raise ValueError("frozen situation changed, or fit already exists")
    t=perf_counter()
    records,scales=collect(cfg)
    load_s=perf_counter()-t
    tick=perf_counter()
    saved,grid=fit_policy(records,scales)
    folds={}
    scored=[]
    for f in range(5):
        other=[r for r in records if r["fold"]!=f]
        model,_=fit_policy(other,scales)
        folds[str(f)]=model
        for r,gains in predict([r for r in records if r["fold"]==f],model):
            chosen,steps=route(gains,model["thresholds"])
            raw,rawsteps=route(gains,(0,0))
            scored.append(dict(identity=r["identity"],fold=f,thresholds=model["thresholds"],actions=steps,chosen=chosen,
                raw_actions=rawsteps,raw_chosen=raw,scores=dict(calibrated=r["loss"][chosen],raw=r["loss"][raw],stop=r["loss"]["target"]),
                candidates=[dict(source=s,destination=d,predicted_gain=g) for (s,d),g in gains.items()]))
    coverage._write(DEST/"fit.json",dict(config_sha256=coverage._digest(DEST/"config.json"),policy=saved,fold_policies=folds,
        loss_scales=scales,calibration_grid=grid,training_clusters=len(cfg["training_cluster_folds"]),
        training_origins=229,training_task_windows=len(records),wall_seconds=perf_counter()-t,
        native_projection_and_utility_assembly_s=load_s,fit_and_nested_threshold_s=perf_counter()-tick))
    with gzip.GzipFile(str(DEST/"r1_actions.json.gz"),"wb",mtime=0) as file:
        file.write(json.dumps(dict(examples=records,held_critic=scored),separators=(",",":"),allow_nan=False).encode())
    print("R1 only trained",len(records),"task windows, margins",saved["thresholds"],flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","train"))
    args=parser.parse_args()
    (freeze if args.stage=="freeze" else train)()
