"""Compare spatial context to extra temporal memory at equal persistent-state width."""

from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import gzip
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib
import traceback

import numpy as np

from prism import data
from prism.memory import discounted_past
from prism.v2 import atlas, dynamics
from prism.v2.context_projector import GainRanker, encode_context
from prism.v2.labels import label_future
from prism.v2.operators import execute
from prism.v2.streaming_memory import MultiTimescaleMemory, StreamingMemory
from scripts import v2_audit_atlas_physical_torsion as audit
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_multitask as joint
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_refit_atlas_physical_torsion import BASE, STEMS
from scripts.v2_replay_atlas_context import restore_model, restore_ranker

PARENT = BASE / "atlas_multitask_physical_torsion_v2"
HALF_LIVES = {"T02":(.25,1.), "T04":(.25,.5,1.), "T11":(.25,.5,1.)}
ARMS = ("fixed_space","fixed_memory","family_gate","prefix_gate")


def gate_features(q, target, span):
    """Compute descriptors available before rollout, using only the fixed span and target."""
    n, width, d = target.shape
    if width != q.task.protocol.history_frames or span.shape != (n,width,1) or d != (2 if q.family=="T02" else 1):
        raise ValueError("gate requires exactly the legal prefix shape")
    if not np.isfinite(target).all() or not np.isfinite(span).all():
        raise ValueError("nonfinite gate input")
    fast,slow = [discounted_past(target.swapaxes(0,1), 2**(-q.task.protocol.stride_ns/h))[-1] for h in (.25,1.)]
    norm = lambda x: np.linalg.norm(x,axis=-1)
    change = np.diff(target,axis=1)
    cov = ((target-target.mean(axis=1,keepdims=True))*(span-span.mean(axis=1,keepdims=True))).mean(axis=1)
    denom = target.std(axis=1)*span.std(axis=1)
    corr = np.divide(cov,denom,out=np.zeros_like(cov),where=denom>1e-12)
    direction = {"above":1., "below":-1.}.get(q.task.prediction.direction,0.)
    margin = np.zeros(n)
    if q.family=="T04":
        margin = direction*(target[:,-1,0]-np.log(q.task.prediction.threshold))
    elif q.family=="T11":
        margin = target[:,-1,0]
    temporal = np.column_stack((norm(change).mean(axis=1),norm(target[:,-1]-target[:,0]),norm(fast-slow),
        norm(target[:,-1]-slow),margin,span[:,-1,0]-span[:,0,0],span.std(axis=1)[:,0],np.abs(corr).max(axis=1)))
    torsion = float(q.task.observable.op=="torsion")
    global_task = float(q.task.observable.op=="gyration")
    desc = np.broadcast_to(np.array((torsion,global_task,direction)),(n,3))
    return desc, np.concatenate((desc,temporal,temporal*torsion,temporal*global_task,temporal*direction),axis=1)


def restore_temporal(state):
    tr = dynamics.TokenDynamics(len(state["decays"])+1, *(np.asarray(state[n]) for n in ("mean","scale","coef","noise")),
                                ridge=controls.RIDGE)
    return MultiTimescaleMemory(tr,state["observed_frames"],tuple(state["decays"]))


def physical_windows(training):
    packed = {}
    for shared in training:
        case = shared.projected
        meta = case.metadata
        if meta["track"]!="train" or meta["replica"]!=1 or meta["cluster"] in packed:
            raise ValueError("one independent training R1 per sequence cluster is required")
        blocks = defaultdict(list)
        for q in case.queries:
            if q.kind=="break":
                continue
            encoded = controls.encode(q.family,q.target/q.encoding_scale)
            x,y = dynamics.make_windows(encoded,q.task.protocol.history_frames)
            blocks[q.model_group].append((q.family,x[::controls.FIT_HOP].copy(),y[::controls.FIT_HOP].copy()))
        packed[meta["cluster"]] = blocks
    return packed


def fit_temporal(packed, allowed, warm, stats):
    models, states = {}, {}
    grouped = defaultdict(list)
    for cluster, groups in packed.items():
        if cluster in allowed:
            for kind, items in groups.items():
                grouped[kind].extend(items)
    for kind, items in grouped.items():
        family = items[0][0]
        x, y = (np.concatenate([v[i] for v in items]) for i in (1,2))
        tick = perf_counter()
        original = StreamingMemory.fit(x,y,half_life_ns=trial.HALF_LIFE_NS,stride_ns=coverage.STRIDE_NS,ridge=controls.RIDGE)
        saved = warm[kind+":target"]
        if saved["training_windows"]!=len(x) or any(not np.allclose(getattr(original.transition,n),saved[n],rtol=0,atol=1e-12)
                                                   for n in ("mean","scale","coef","noise")):
            raise ValueError("time and space routes use different base fit windows or features")
        stats["verify_old_fit_s"] += perf_counter()-tick
        tick = perf_counter()
        model = models[kind] = MultiTimescaleMemory.fit(x,y,half_lives_ns=HALF_LIVES[family],stride_ns=coverage.STRIDE_NS,
                                                         ridge=controls.RIDGE)
        stats["fit_multiscale_s"] += perf_counter()-tick
        space = warm[kind+":augmented_distance"]
        if model.cached_scalars != space["persistent_scalars"]:
            raise ValueError("a temporal route exceeds its fixed-span state budget")
        states[kind] = dict(cached_scalars=model.cached_scalars, training_windows=len(x), decays=model.decays,
            observed_frames=model.observed_frames, **{n:getattr(model.transition,n).tolist() for n in ("mean","scale","coef","noise")})
    return models, states


def inputs(q, fixed, replay=False):
    width = q.task.protocol.history_frames
    indices = np.arange(width)[None] if replay else np.asarray(q.starts)[:,None]+np.arange(1-width,1)
    target = controls.encode(q.family,q.target[indices]/q.encoding_scale)
    candidate = q.candidates[fixed]
    if candidate.node.op!="distance" or not candidate.name.endswith("/span_first_last"):
        raise ValueError("the spatial route must use the registered first/last-group span")
    span = encode_context(q.context[indices,fixed,None],(candidate,))
    return target,span


def routes(q, target, span, identifiers, space, temporal, protocol, timings, *, training, gate=None):
    d = target.shape[-1]
    if temporal.cached_scalars != space.cached_scalars:
        raise ValueError("budget mismatch during rollout")
    seeds,blocks = joint.seeds_and_blocks(q.family,protocol,training=training)
    keys = trial.forecast_seed_keys(identifiers)
    joint_input = np.concatenate((target,span),axis=2)
    result = defaultdict(list)
    for seed in seeds:
        tick = perf_counter()
        noise = trial.forecast_innovations(keys,seed,q.task.horizon_frames,d+1,blocks)
        timings["rng_s"] += perf_counter()-tick
        tick = perf_counter()
        xy = space.generate_batch(joint_input,noise)
        space_path = controls.decode(q.family,xy[...,:d])*q.encoding_scale
        timings["fixed_space_generate_decode_s"] += perf_counter()-tick
        tick = perf_counter()
        z = temporal.generate_batch(target,noise[...,:d])
        mem_path = controls.decode(q.family,z)*q.encoding_scale
        timings["fixed_memory_generate_decode_s"] += perf_counter()-tick
        result["fixed_space"].append(space_path)
        result["fixed_memory"].append(mem_path)
        if gate is not None:
            tick = perf_counter()
            selected = np.empty_like(mem_path)
            if np.any(gate):
                selected[gate] = controls.decode(q.family,temporal.generate_batch(target[gate],noise[gate,...,:d]))*q.encoding_scale
            if np.any(~gate):
                selected[~gate] = controls.decode(q.family,space.generate_batch(joint_input[~gate],noise[~gate])[...,:d])*q.encoding_scale
            timings["executed_prefix_gate_generate_decode_s"] += perf_counter()-tick
            diff = np.max(np.abs(selected-np.where(gate[:,None,None],mem_path,space_path)))
            if diff>1e-10:
                raise ValueError("routed generation failed to reproduce the registered arm")
            result["prefix_gate"].append(selected)
    return result


def scores(q, predictions, labels):
    return {a:np.stack([trial.score_ensembles(q.task,q.family,p[:,None],labels)[:,0] for p in paths],axis=-1)
            for a,paths in predictions.items()}


def batch_ids(case,q):
    meta = {k:case.metadata[k] for k in joint.KEYS}
    return [dict(meta,query=q.task.id,kind=q.kind,family=q.family,origin=s) for s in q.starts]


def fit_gate(records):
    cells = Counter((r["family"],r["cluster"]) for r in records)
    sizes = Counter(f for f,c in cells)
    weights = np.array([1/(sizes[r["family"]]*cells[r["family"],r["cluster"]]) for r in records])
    gain = np.array([r["gain"] for r in records])
    family = np.array([r["family"] for r in records])
    averages, scales = {}, {}
    for name in joint.FAMILIES:
        subset = family==name
        averages[name] = float(np.average(gain[subset],weights=weights[subset]))
        scales[name] = max(float(np.average(np.abs(gain[subset]),weights=weights[subset])),1e-12)
    normalized = np.array([r["gain"]/scales[r["family"]] for r in records])
    ranker = GainRanker.fit(np.asarray([r["features"] for r in records]),normalized,weights,ridge=trial.GAIN_RIDGE)
    return ranker,averages,scales


def train(training, packed, folds, fit, prior_bank, protocol, times):
    records, states = [], {}
    for fold in sorted(set(folds.values())):
        held = {c for c,v in folds.items() if v==fold}
        warm = fit["folds"][str(fold)]
        if set(warm["held_clusters"])!=held:
            raise ValueError("the two rollout arms require identical held-out clusters")
        allowed = set(folds)-held
        mem, saved = fit_temporal(packed,allowed,warm["dynamics"],times)
        space = {kind:restore_model(warm["dynamics"][kind+":augmented_distance"],controls.RIDGE) for kind in mem}
        states[str(fold)] = dict(held_clusters=sorted(held),training_clusters=sorted(allowed),models=saved)
        for shared in training:
            case = shared.projected
            if case.metadata["cluster"] not in held:
                continue
            for q in joint.batches(shared):
                target,span = inputs(q,shared.fixed)
                _,features = gate_features(q,target,span)
                ids = batch_ids(case,q)
                keys = [controls._window_key(r) for r in ids]
                paths = routes(q,target,span,keys,space[q.model_group],mem[q.model_group],protocol,times,training=True)
                evaluated = scores(q,paths,joint.labels_for(q))
                for i,(key,row) in enumerate(zip(keys,ids,strict=True)):
                    family,old_fold,names,bank = prior_bank.pop(key)
                    if ((family,old_fold)!=(q.family,fold) or names[shared.fixed]!=shared.bank[shared.fixed].name
                            or np.max(np.abs(evaluated["fixed_space"][i]-bank[shared.fixed+1]))>1e-12):
                        raise ValueError("space route differs from its original held-fold candidate")
                    by_seed = {k:v[i].tolist() for k,v in evaluated.items()}
                    gain = np.mean(evaluated["fixed_space"][i]-evaluated["fixed_memory"][i])
                    records.append(dict(row,fold=fold,features=features[i].tolist(),gain=float(gain),seeded=by_seed))
        print("fold",fold,"training utilities",len(records),flush=True)
    if prior_bank:
        raise ValueError("registered R1 windows missing")
    return states,records


def predict(q, target,span,ranker,averages):
    _,features = gate_features(q,target,span)
    gains = ranker.predict(features)
    return gains, gains>0, averages[q.family]>0


def evaluate(shared, mem, space, ranker, averages, protocol, parent, times):
    rows = []
    for q in joint.batches(shared):
        target,span = inputs(q,shared.fixed)
        tick = perf_counter()
        gains,gate,constant = predict(q,target,span,ranker,averages)
        times["prefix_gate_features_and_decision_s"] += perf_counter()-tick
        ids = batch_ids(shared.projected,q)
        keys = [controls._window_key(r) for r in ids]
        predicted = routes(q,target,span,keys,space[q.model_group],mem[q.model_group],protocol,times,training=False,gate=gate)
        bank = scores(q,predicted,joint.labels_for(q))
        bank["family_gate"] = bank["fixed_memory" if constant else "fixed_space"]
        for i,(key,row) in enumerate(zip(keys,ids,strict=True)):
            old = parent.pop(key)
            if (old["choices"]["fixed_aux"] != shared.fixed or np.max(np.abs(bank["fixed_space"][i]-old["seeded"]["fixed_aux"]))>1e-12):
                raise ValueError("same-window fixed-span rollout does not match the physical warm checkpoint")
            seeded = {name:score[i].tolist() for name,score in bank.items()}
            seeded.update(target_stream=old["seeded"]["target_stream"],learned_space=old["seeded"]["from_"+q.family],
                          learned_space_stop=old["seeded"]["learned_stop"],target_history_var=old["seeded"]["target_history_var"])
            values = {a:float(np.mean(v)) for a,v in seeded.items()}
            for name in ("persistence","train_climatology"):
                if name in old["scores"]:
                    values[name]=old["scores"][name]
            if "event_lead" in old:
                row["event_lead"]=old["event_lead"]
            row.update(seeded=seeded,scores=values,choose_memory=bool(gate[i]),family_choose_memory=bool(constant),
                       predicted_normalized_gain=float(gains[i]),trials=old["trials"],target_atoms=len(q.bound.atom_indices),
                       target_plus_span_atoms=len(set(q.bound.atom_indices)|set(shared.bank[shared.fixed].atoms)),
                       cached_scalars=mem[q.model_group].cached_scalars)
            rows.append(row)
    return rows


def summarize(rows):
    stats = controls.summarize(rows)
    rng = np.random.default_rng(controls.BOOTSTRAP_SEED)
    paired,decisions = {},{}
    for role,families in stats.items():
        for family in joint.FAMILIES:
            arms = families[family]
            n = arms["fixed_space"]["clusters"]
            draws = rng.integers(n,size=(5000,n))
            group = paired.setdefault(role,{}).setdefault(family,{})
            for a in ("prefix_gate","family_gate","fixed_memory"):
                for b in ("fixed_space","fixed_memory","family_gate","target_stream","learned_space","learned_space_stop","target_history_var"):
                    if a!=b:
                        d = np.asarray(arms[a]["cluster_scores"])-arms[b]["cluster_scores"]
                        group[a+"-"+b] = dict(mean=float(d.mean()),ci95=np.quantile(d[draws].mean(axis=1),[.025,.975]).tolist())
            selected = [r for r in rows if (r["track"],r["family"])==(role,family)]
            decisions.setdefault(role,{})[family] = dict(windows=len(selected),prefix_chooses_memory=sum(r["choose_memory"] for r in selected),
                family_chooses_memory=sum(r["family_choose_memory"] for r in selected),cached_scalars=selected[0]["cached_scalars"],
                target_atoms_mean=float(np.mean([r["target_atoms"] for r in selected])),
                target_plus_span_atoms_mean=float(np.mean([r["target_plus_span_atoms"] for r in selected])))
    return dict(scores=stats,paired=paired,decisions=decisions)


def replay(root,cases,protocol,layouts,rows,saved,warm):
    mem={k:restore_temporal(v) for k,v in saved["models"].items()}
    space={k:restore_model(warm["models"][k+":augmented_distance"],controls.RIDGE) for k in mem}
    gate=restore_ranker(saved["ranker"])
    indexed={(controls._case_key(r),r["origin"],r["family"]):r for r in rows}
    evidence,counts=[],Counter()
    for case,_,reg in cases:
        role=case["track"]
        if role=="train" or counts[role]>=2:
            continue
        w=next((r for r in reg["risk"] if r["tasks"]),None)
        if w is None:
            continue
        key=controls._case_key(case)
        shared, replica, observed, stride = joint.rebuild_prefix(root,case,reg,w,protocol,layouts[key])
        o=w["origin"]
        now=[]
        for q in shared.projected.queries:
            if q.task.id not in w["tasks"].values():
                continue
            row=indexed[key,o,q.family]
            target,span=inputs(q,shared.fixed,True)
            gains,select,fixed=predict(q,target,span,gate,saved["family_mean_gain"])
            if bool(select[0])!=row["choose_memory"] or bool(fixed)!=row["family_choose_memory"]:
                raise ValueError("independent gate choice changed")
            paths=routes(q,target,span,[controls._window_key(row)],space[q.model_group],mem[q.model_group],protocol,
                         defaultdict(float),training=False,gate=select)
            now.append((q,row,paths,fixed))
        horizon=protocol["horizon_frames"]
        future=atlas.build_structure(replica,np.arange(o+1,o+horizon+1)*stride)
        if coverage._tag(replica.path)!=case["xtc_stat"]:
            raise ValueError("source changed during native replay")
        checks=[]
        for q,row,paths,fixed in now:
            label=label_future(q.task,np.r_[q.target,execute(q.task.observable,future)],len(q.target)-1)
            measured=scores(q,paths,[label])
            measured["family_gate"]=measured["fixed_memory" if fixed else "fixed_space"]
            deltas={a:float(np.max(np.abs(v[0]-row["seeded"][a]))) for a,v in measured.items()}
            if max(deltas.values())>1e-12:
                raise ValueError("independent gate scores changed")
            checks.append(dict(family=q.family,query=q.task.id,choose_memory=row["choose_memory"],delta=deltas,
                               seeded={k:v[0].tolist() for k,v in measured.items()}))
        evidence.append(dict(case=key,origin=o,results=checks,legal_prefix_frames=observed.n_frames))
        counts[role]+=1
    if set(counts.values())!={2} or len(counts)!=3:
        raise ValueError("incomplete native replay")
    return evidence


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,choices=range(1,9),default=4)
    args=parser.parse_args()
    paths={k:args.out.with_suffix(s) for k,s in (("config",".config.json"),("fit",".fit.json"),("raw",".raw.json.gz"),
        ("summary",".summary.json"),("replay",".replay.json"),("failure",".failure.json"))}
    if any(p.exists() for p in paths.values()):
        raise FileExistsError(args.out)
    prior,summary=audit.checked_run(PARENT)
    fit=json.loads(PARENT.with_suffix(".fit.json").read_bytes())
    parent=json.loads(PARENT.with_suffix(".config.json").read_bytes())
    lineage=json.loads(PARENT.with_suffix(".lineage.json").read_bytes())
    if lineage["stage"]!="warm" or parent["dynamics"]["memory_half_life_ns"]!=1. or trial.HALF_LIFE_NS!=1:
        raise ValueError("corrected one-step 1 ns warm checkpoint required")
    cases,protocol,folds,registry,_,_=joint.load_inputs(Namespace(**{k:BASE/n for k,n in STEMS.items()}))
    if folds!=parent["training_cluster_folds"]:
        raise ValueError("registered R1 folds changed")
    deps=[PARENT.with_suffix(s) for s in (".config.json",".fit.json",".raw.json.gz",".summary.json",".lineage.json",".audit.json")]
    code=("scripts/v2_benchmark_atlas_space_time.py","scripts/v2_benchmark_atlas_multitask.py","scripts/v2_benchmark_atlas_context.py",
          "prism/v2/streaming_memory.py","prism/v2/context_projector.py","prism/v2/dynamics.py","prism/v2/operators.py")
    coverage._write(paths["config"],dict(schema="prism-atlas-space-time-equal-state-v1",parent={str(p):coverage._digest(p) for p in deps},
        code_sha256={s:coverage._digest(coverage.ROOT/s) for s in code},code_commit=subprocess.check_output(
        ["git","rev-parse","HEAD"],text=True).strip(),source_folds=folds,physical_grid=parent["grid"],metrics=parent["metrics"],
        sampling=dict(train_paths=trial.SAMPLES*joint.TRAIN_BLOCKS,development=parent["rollout"]),
        training=dict(hop=controls.FIT_HOP,ridge=controls.RIDGE,objective="training R1 one-step ridge, identical target windows",
                      gate_ridge=trial.GAIN_RIDGE,weights="equal families, clusters within family, and windows within cluster",
                      positive_gain_routes_to="extra temporal memory",tie="fixed span"),
        space="target and static first/last group C-alpha span; current plus 1 ns EMA",
        temporal=dict(half_lives_ns=HALF_LIVES,persistent_scalars=dict(T02=6,T04=4,T11=4)),
        prefix_gate="task operator, direction, target increment/drift, EMA disagreement, event margin, span drift, "
                    "span variation and target-span correlation; no IDs or future values",
        diagnostics="same seeds and common random innovation coordinates; exclusive route additionally timed and scored",
        workers=args.workers))
    digest=coverage._digest(paths["config"])
    print(paths["config"],digest,flush=True)
    root=Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
    start=perf_counter()
    train_cost,dev=defaultdict(float),defaultdict(float)
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            train_native=[]
            for shared,t in pool.map(joint.project_case,[(root,c,a,protocol,r) for c,a,r in cases if c["track"]=="train"]):
                train_native.append(shared)
                train_cost["projection_worker_s"]+=t
        packed=physical_windows(train_native)
        folded,records=train(train_native,packed,folds,fit,audit.indexed_banks(prior,True),protocol,train_cost)
        if Counter(r["family"] for r in records)!={f:registry["train"]["common_origins"] for f in joint.FAMILIES}:
            raise ValueError("R1 utility fit missed registered tasks")
        t=perf_counter()
        ranker,averages,scales=fit_gate(records)
        train_cost["fit_gate_s"]+=perf_counter()-t
        mem,final=fit_temporal(packed,set(folds),fit["models"],train_cost)
        space={k:restore_model(fit["models"][k+":augmented_distance"],controls.RIDGE) for k in mem}
        coverage._write(paths["fit"],dict(config_sha256=digest,models=final,folds=folded,parent_fit_sha256=summary["fit_sha256"],
            ranker=trial.ranker_artifact({"gate":ranker})["gate"],family_mean_gain=averages,gain_scales=scales))
        previous={controls._window_key(r):r for r in prior["rows"]}
        layouts={controls._case_key(r["record"]):r for r in prior["layouts"]}
        rows=[]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for shared,t in pool.map(joint.project_case,[(root,c,a,protocol,r) for c,a,r in cases if c["track"]!="train"]):
                key=controls._case_key(shared.projected.metadata)
                if json.loads(json.dumps(joint.case_layout(shared)))!=layouts[key]:
                    raise ValueError("the static physical mapping changed")
                dev["projection_worker_s"]+=t
                rows.extend(evaluate(shared,mem,space,ranker,averages,protocol,previous,dev))
        if previous:
            raise ValueError("unscored development tasks")
        verified=replay(root,cases,protocol,layouts,rows,json.loads(paths["fit"].read_bytes()),fit)
        fit_hash=coverage._digest(paths["fit"])
        coverage._write(paths["replay"],dict(config_sha256=digest,fit_sha256=fit_hash,failures=[],results=verified))
        with paths["raw"].open("xb") as f,gzip.GzipFile(fileobj=f,mode="wb",mtime=0) as z:
            z.write(json.dumps(dict(training=records,rows=rows),separators=(",",":"),allow_nan=False).encode())
        coverage._write(paths["summary"],dict(config_sha256=digest,fit_sha256=fit_hash,replay_sha256=coverage._digest(paths["replay"]),
            raw_sha256=coverage._digest(paths["raw"]),failures=[],elapsed_s=perf_counter()-start,timings_s=dict(train=train_cost,development=dev),
            **summarize(rows)))
    except Exception:
        coverage._write(paths["failure"],dict(config_sha256=digest,elapsed_s=perf_counter()-start,error=traceback.format_exc(),
                                             timings_s=dict(train=train_cost,development=dev)))
        raise
    print(paths["summary"],len(rows),"development task windows",flush=True)


if __name__=="__main__":
    main()
