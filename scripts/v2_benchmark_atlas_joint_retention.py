"""Freeze and evaluate joint physical variable and retained-history selection on ATLAS development."""
from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib

import numpy as np

from prism.v2 import dynamics
from prism.v2.context_projector import GainRanker, context_mapping, encode_context
from prism.v2.query_projector import project_query
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_multitask as joint
from scripts import v2_benchmark_atlas_space_time as spacetime
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_refit_atlas_physical_torsion import BASE, STEMS

DEST = BASE / "atlas_joint_retention_v1"
ACTIONS = ("target_1", "target_2", "target_long", "bend_1", "bend_2", "contact_1",
           "contact_2", "span_1", "span_2")
CHANNELS = ("bend", "contact", "span")
CAP = {"T02": 6, "T04": 4, "T11": 4}
FULL_CAP = np.asarray((2,4,6,8))
NATIVE = {"T02": 3, "T04": 5, "T11": 7}
FAMILIES = joint.FAMILIES
FIELDS = ("mean", "scale", "coef", "noise")


def action_shape(family, name):
    channel, level = name.rsplit("_", 1)
    d = (2 if family == "T02" else 1) + (channel != "target")
    return (CAP[family] // d if level == "long" else int(level)), d


def choose(gain):
    """Both rules use the same predictions, action order resolves exact ties."""
    choices = ((0, 1, 2), (3, 4), (5, 6), (7, 8))
    first_stage = np.argmax([gain[a[0]] for a in choices])
    eligible = choices[first_stage]
    return int(eligible[np.argmax(gain[list(eligible)])]), int(np.argmax(gain))


def indices(shared):
    operators = [c.node.op for c in shared.bank]
    return {"bend": operators.index("angle"), "contact": operators.index("soft_contact"), "span": shared.fixed}


def read(path):
    return json.loads(path.read_bytes())


def write(name, value):
    coverage._write(DEST / name, value)


def files():
    names = [str(Path(__file__).resolve().relative_to(coverage.ROOT)),
             "scripts/v2_benchmark_atlas_context.py", "scripts/v2_benchmark_atlas_multitask.py",
             "scripts/v2_benchmark_atlas_controls.py", "scripts/v2_benchmark_atlas_space_time.py",
             "prism/v2/operators.py", "prism/v2/query_projector.py", "prism/v2/context_projector.py",
             "prism/v2/dynamics.py", "prism/v2/taskspec.py", "prism/v2/labels.py",
             str(BASE/"atlas_multitask_physical_torsion_v2.lineage.json"),
             str(BASE/"atlas_observation_retention_v1"/"config.json"),
             str(BASE/"atlas_multitask_protocol_v1.config.json"), str(BASE/"atlas_multitask_protocol_v1.coverage.json")]
    return {name: coverage._digest(coverage.ROOT/name) for name in names}


def freeze():
    DEST.mkdir(exist_ok=True)
    if (DEST/"config.json").exists():
        raise FileExistsError("protocol already frozen")
    j = read(BASE/"atlas_multitask_protocol_v1.config.json")
    primary = read(BASE/"atlas_observation_retention_v1"/"config.json")
    write("config.json", dict(schema="prism-atlas-joint-observation-retention-v1", source_sha256=files(),
        commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        folds=j["training_cluster_folds"], replay_origins=primary["prefixes"], common_origins=dict(
        train=229, validation_replica=226, validation_replica_3=240, validation_protein=496),
        cohort="frozen ATLAS registered same-origin T02 T04 T11; developer tracks only; unopened confirmation excluded",
        W=21, physical_stride_ns=.1, horizon_ns=5, state_cap=CAP, physical_actions=ACTIONS,
        action_shapes={f:{a:action_shape(f,a) for a in ACTIONS} for f in FAMILIES},
        spatial_programs="static shared bank, first registered bend, first soft contact, first/last CA-group span",
        train="per model group phi/psi/distance/gyration, channel and H AR(H) established TokenDynamics one-step ridge; "
              "only R1 non-break distinct target trajectories with aligned common target times starting at frame 4",
        fit_hop=controls.FIT_HOP, transition_ridge=controls.RIDGE, selector_ridge=trial.GAIN_RIDGE,
        utility="five frozen leave-cluster-fold-out R1 fits, score all 9 legal actions with paired noise, train one "
                "weighted ridge for each action's gain over target_1; scale by weighted family average loss of target_1. "
                "Features are prior prefix_gate descriptors of target and three fixed physical programs.",
        train_draws="each registered seed and original 128 draws", dev_draws={f:joint.seeds_and_blocks(f,j["t11_protocol"])
        for f in FAMILIES}, draws_per_block=trial.SAMPLES, policy_arms=["fixed_global","fixed_family","sequential",
        "joint","local_short","target_long","stop","swapped_next","swapped_previous","joint_full_cap","sequential_full_cap","fixed_family_full_cap"],
        sequential="choose spatial action at H=1 then best permitted H for that spatial action using identical fitted gains",
        joint="maximum among all nine fitted gains; STOP gain set to zero; ties use published action order",
        swapping="apply the other family's chosen action from the same origin, resolving target_long within recipient cap",
        fixed="mean normalized out-of-fold R1 loss, equal families, within-family equal clusters then windows",
        primary="joint minus sequential, 9 track/family cells. For exploratory interval 5000 paired sequence-cluster draws; "
                "global superiority requires negative upper bounds on all 3 unseen task families and same direction on both replicas",
        bootstrap_seed=controls.BOOTSTRAP_SEED, confirmatory_tuning=False))


def train_windows(training):
    result = {}
    for shared in training:
        bank = indices(shared)
        bucket = defaultdict(list)
        for q in shared.projected.queries:
            if q.kind == "break":
                continue  # the corresponding formation query shares the same target trace
            z = controls.encode(q.family, q.target/q.encoding_scale)
            aux = {c: encode_context(q.context[:, i:i+1], (shared.bank[i],)) for c,i in bank.items()}
            for name in ACTIONS:
                channel = name.split("_")[0]
                h, _ = action_shape(q.family,name)
                values = z if channel == "target" else np.column_stack((z,aux[channel]))
                t = np.arange(4,len(values),controls.FIT_HOP)
                bucket[q.model_group,name].append((values[t[:,None]-np.arange(h,0,-1)], values[t,None]))
        result[shared.projected.metadata["cluster"]] = {
            k:tuple(np.concatenate(v) for v in zip(*pairs,strict=True)) for k,pairs in bucket.items()}
    if len(result)!=len(training):
        raise ValueError("expected one registered R1 trajectory per cluster")
    return result


def fit_models(packed, allowed):
    trained, saved = {}, {}
    for key in next(iter(packed.values())):
        x,y = (np.concatenate(parts) for parts in zip(*(packed[c][key] for c in sorted(allowed)), strict=True))
        model = trained[key] = dynamics.TokenDynamics.fit(x,y,ridge=controls.RIDGE)
        saved["/".join(key)] = dict(history=model.history, training_rows=len(x), **{
            field:getattr(model,field).tolist() for field in FIELDS})
    return trained,saved


def restore_models(saved):
    return {tuple(key.split("/")):dynamics.TokenDynamics(row["history"],*(np.asarray(row[k]) for k in FIELDS),
                ridge=controls.RIDGE) for key,row in saved.items()}


def descriptors(q, target, context, bank, ix):
    z = controls.encode(q.family, target / q.encoding_scale)
    columns = []
    for i in ix.values():
        aux = encode_context(context[...,i:i+1],(bank[i],))
        _, full = spacetime.gate_features(q,z,aux)
        columns.append(full)
    return np.column_stack(columns)


def histories(q, native, target, context, bank, ix):
    """Initialize all counterfactuals. Each returned dense owned array contains just H encoded coordinates."""
    materialized, costs = {}, {}
    for name in ACTIONS:
        tick = perf_counter()
        h, d = action_shape(q.family,name)
        channel = name.split("_")[0]
        candidate = None if channel=="target" else bank[ix[channel]]
        states = []
        for j in range(len(target)):
            if native is None:  # offline OOF label fitting from preprojected R1 training traces
                physical = target[j,-h:,None]
                if candidate is not None:
                    physical = np.column_stack((physical,context[j,-h:,ix[channel]]))
            else:
                given = native[j]
                bound = project_query(q.task,given,retained_frames=h)
                if bound.observed_frames != 21 or bound.retained_frames != h:
                    raise ValueError("normal API returned the wrong suffix length")
                mapping = context_mapping(q.task,bound,candidate)
                physical = bound.values if candidate is None else mapping.project(replace(given,xyz_nm=given.xyz_nm[-h:]))
                if not np.allclose(physical[:,0],target[j,-h:],rtol=0,atol=1e-10):
                    raise ValueError("public projector and independent target-trace projection disagree")
                if candidate is not None and not np.allclose(physical[:,1],context[j,-h:,ix[channel]],rtol=0,atol=1e-10):
                    raise ValueError("public and cached auxiliary geometry disagree")
            z = controls.encode(q.family,physical[:,0]/q.encoding_scale)
            if candidate is not None:
                z = np.column_stack((z,encode_context(physical[:,1:],(candidate,))))
            if z.shape!=(h,d) or z.size>CAP[q.family]:
                raise ValueError("returned history violates the persistent state budget")
            states.append(z)
        materialized[name] = np.stack(states)
        atoms = set(q.bound.atom_indices) | (set(candidate.atoms) if candidate else set())
        costs[name] = dict(H=h,physical_variables=1+int(candidate is not None),encoded_width=d,persistent_scalars=h*d,
            persistent_bytes=8*h*d,physical_scalars=h*(1+int(candidate is not None)),selected_atoms=len(atoms),
            mapped_cartesian_scalars=3*h*len(atoms),program_nodes=q.bound.mapping.n_nodes+(candidate.node.n_nodes if candidate else 0),
            projection_seconds_per_origin=(perf_counter()-tick)/len(target))
    return materialized,costs


def generate(q, identifiers, materialized, models, protocol, training):
    seeds,blocks = joint.seeds_and_blocks(q.family,protocol,training=training)
    keys = trial.forecast_seed_keys([controls._window_key(r) for r in identifiers])
    d = 2 if q.family=="T02" else 1
    noise = [trial.forecast_innovations(keys,s,q.task.horizon_frames,d+1,blocks) for s in seeds]
    for name, state in materialized.items():
        tick = perf_counter()
        paths = []
        for normal in noise:
            output = dynamics.generate_batch(models[q.model_group,name],state,normal[...,:state.shape[-1]])
            paths.append(controls.decode(q.family,output[...,:d])*q.encoding_scale)
        yield name,paths,(perf_counter()-tick)/len(identifiers)


def projected_case(args):
    root,meta,local,protocol,reg = args
    reference,observed = trial.load_case_geometry(root,meta,local)
    pre = trial.project_registered_queries(meta,local,reference,observed,expanded_context=True)
    return joint.prepare_case(meta,reference,observed,pre.queries,protocol,reg),observed


def evaluate(shared, native, models, protocol, *, training):
    rows = []
    ix = indices(shared)
    for q in joint.batches(shared):
        starts = np.asarray(q.starts)
        offsets = starts[:,None]-20+np.arange(21)
        target,context = q.target[offsets],q.context[offsets]
        tick = perf_counter()
        features = descriptors(q,target,context,shared.bank,ix)
        feature_seconds = (perf_counter()-tick)/len(target)
        prefixes = None if native is None else [replace(native,xyz_nm=native.xyz_nm[i:i+21]) for i in starts-20]
        states,costs = histories(q,prefixes,target,context,shared.bank,ix)
        ids = spacetime.batch_ids(shared.projected,q)
        out = [dict(r,features=v.tolist(),action_scores={},state_costs={},path_checks={}) for r,v in zip(ids,features)]
        for name,paths,elapsed in generate(q,ids,states,models,protocol,training):
            labels = joint.labels_for(q)
            scores = np.stack([trial.score_ensembles(q.task,q.family,p[:,None],labels)[:,0] for p in paths],axis=-1)
            for j,row in enumerate(out):
                row["action_scores"][name]=scores[j].tolist()
                row["state_costs"][name]=dict(costs[name],generate_decode_seconds_per_origin=elapsed)
                row["path_checks"][name]=[p[j,0,[0,24,49]].tolist() for p in paths]
        selection_atoms = set(q.bound.atom_indices).union(*(shared.bank[i].atoms for i in ix.values()))
        for row in out:
            row["prefix_feature_seconds"] = feature_seconds
            row["mapping_indices"] = ix
            row["candidate_names"] = [shared.bank[i].name for i in ix.values()]
            row["prefix_selection_cartesian_scalars"]=21*3*len(selection_atoms)
        rows.extend(out)
    return rows


def development_job(args):
    source,models,protocol = args
    shared,native = projected_case(source)
    return evaluate(shared,native,models,protocol,training=False),joint.case_layout(shared)


def fit_selection(rows):
    family_cluster = Counter((r["family"],r["cluster"]) for r in rows)
    clusters = Counter(f for f,c in family_cluster)
    w = np.asarray([1./(clusters[r["family"]]*family_cluster[r["family"],r["cluster"]]) for r in rows])
    features = np.asarray([r["features"] for r in rows])
    losses = np.asarray([[np.mean(r["action_scores"][a]) for a in ACTIONS] for r in rows])
    family = np.asarray([r["family"] for r in rows])
    scales, fixed, cap_fixed = {},{},{}
    for f in FAMILIES:
        ids = family==f
        means = np.average(losses[ids],axis=0,weights=w[ids])
        scales[f] = float(max(means[0],1e-12))
        fixed[f] = int(np.argmin(means))
        cap_fixed[f] = int(FULL_CAP[np.argmin(means[FULL_CAP])])
    norm = losses / np.asarray([scales[f] for f in family])[:,None]
    rankers = [GainRanker.fit(features,norm[:,0]-norm[:,j],w,ridge=trial.GAIN_RIDGE) for j in range(len(ACTIONS))]
    return dict(rankers=[dict(mean=r.mean.tolist(),scale=r.scale.tolist(),coef=r.coef.tolist(),
            intercept=r.intercept) for r in rankers],scales=scales,fixed_family=fixed,fixed_family_full_cap=cap_fixed,
            fixed_global=int(np.argmin(np.average(norm,axis=0,weights=w))))


def rankers_from(saved):
    return [GainRanker(np.asarray(r["mean"]),np.asarray(r["scale"]),np.asarray(r["coef"]),r["intercept"])
            for r in saved["rankers"]]


def policy(rows, saved, prior=None):
    rankers = rankers_from(saved)
    start = perf_counter()
    features = np.asarray([r["features"] for r in rows])
    gains = np.column_stack([model.predict(features) for model in rankers])
    selected = [choose(v) for v in gains]
    decision_seconds = (perf_counter()-start)/len(rows)
    decisions = {}
    input_costs = {}
    for i,r in enumerate(rows):
        key = (r["track"],r["system"],r["origin"])
        decisions.setdefault(key,{})[r["family"]] = selected[i][1]
        input_costs.setdefault(key,{})[r["family"]] = (r["prefix_selection_cartesian_scalars"],r["prefix_feature_seconds"])
    for i,row in enumerate(rows):
        f = row["family"]
        origin_actions = decisions[row["track"],row["system"],row["origin"]]
        if set(origin_actions)!=set(FAMILIES):
            raise ValueError("all policies require a common three-task origin")
        fi = FAMILIES.index(f)
        arms = dict(fixed_global=saved["fixed_global"],fixed_family=saved["fixed_family"][f],
            sequential=selected[i][0],joint=selected[i][1],stop=0,target_long=2,local_short=NATIVE[f],
            swapped_next=origin_actions[FAMILIES[(fi+1)%3]],swapped_previous=origin_actions[FAMILIES[(fi-1)%3]])
        first = int(np.argmax(gains[i,[0,3,5,7]]))
        arms.update(joint_full_cap=int(FULL_CAP[np.argmax(gains[i,FULL_CAP])]),
                    sequential_full_cap=int(FULL_CAP[first]),fixed_family_full_cap=saved["fixed_family_full_cap"][f])
        row["choices"]={k:ACTIONS[a] for k,a in arms.items()}
        by_family=input_costs[row["track"],row["system"],row["origin"]]
        row["selector_cost_by_policy"]={a:by_family[source] for a,source in {
            "joint":f,"sequential":f,"joint_full_cap":f,"sequential_full_cap":f,
            "swapped_next":FAMILIES[(fi+1)%3],"swapped_previous":FAMILIES[(fi-1)%3]}.items()}
        row["gains"]=gains[i].tolist()
        row["decision_seconds_per_origin"]=decision_seconds
        row["scores"]={k:float(np.mean(row["action_scores"][ACTIONS[a]])) for k,a in arms.items()}
        if prior is not None:
            previous=prior[controls._window_key(row)]
            if (previous["family"],previous["kind"])!=(row["family"],row["kind"]):
                raise ValueError("reference task identity differs")
            for arm in ("target_history_var","persistence","train_climatology","target_stream","fixed_aux","direct_hgb"):
                if arm in previous["scores"]:
                    row["scores"][arm]=previous["scores"][arm]


def summaries(rows):
    grouped=defaultdict(list)
    for r in rows:
        grouped[r["track"],r["family"]].append(r)
    out={}
    for (track,f),subset in sorted(grouped.items()):
        rng=np.random.default_rng(controls.BOOTSTRAP_SEED)
        arms=list(subset[0]["scores"])
        clusters=sorted({r["cluster"] for r in subset})
        proteins=defaultdict(set)
        for r in subset:
            proteins[r["cluster"]].add(r["system"])
        draws=rng.integers(len(clusters),size=(5000,len(clusters)))
        def cluster_means(extract):
            return np.asarray([np.mean([np.mean([extract(r) for r in subset if r["system"]==p])
                                        for p in sorted(proteins[c])]) for c in clusters])
        values={a:cluster_means(lambda r:r["scores"][a]) for a in arms}
        differences={}
        for a in arms:
            if a=="joint":
                continue
            diff=values["joint"]-values[a]
            differences["joint_minus_"+a]=dict(mean=float(diff.mean()),ci95=np.quantile(diff[draws].mean(axis=1),[.025,.975]).tolist())
        full_diff=values["joint_full_cap"]-values["sequential_full_cap"]
        differences["joint_full_cap_minus_sequential_full_cap"]=dict(mean=float(full_diff.mean()),
                ci95=np.quantile(full_diff[draws].mean(axis=1),[.025,.975]).tolist())
        costs={}
        for a in subset[0]["choices"]:
            choices=Counter(r["choices"][a] for r in subset)
            fields=("persistent_scalars","physical_scalars","program_nodes","mapped_cartesian_scalars","selected_atoms",
                    "projection_seconds_per_origin","generate_decode_seconds_per_origin")
            avg={k:float(np.mean([r["state_costs"][r["choices"][a]][k] for r in subset])) for k in fields}
            learned=a in subset[0]["selector_cost_by_policy"]
            avg["mean_selector_input_cartesian_scalars"] = float(np.mean([r["selector_cost_by_policy"][a][0] for r in subset])) if learned else 0
            avg["mean_prefix_feature_seconds"]=float(np.mean([r["selector_cost_by_policy"][a][1] for r in subset])) if learned else 0.
            avg["mean_policy_inference_seconds"]=float(np.mean([r["decision_seconds_per_origin"] for r in subset])) if learned else 0.
            costs[a]=dict(action_counts=dict(choices),mean_per_origin=avg)
        out.setdefault(track,{})[f]=dict(windows=len(subset),clusters=clusters,mean={a:float(v.mean()) for a,v in values.items()},
              per_cluster={a:v.tolist() for a,v in values.items()},differences=differences,costs=costs,
              differing_joint_vs_sequential=sum(r["choices"]["joint"]!=r["choices"]["sequential"] for r in subset))
    return out


def independent(root, sources, rows, layouts, protocol, model_save, selector_save, registry):
    """Seek only the permitted native frames, finish generation, then seek future for scoring."""
    from prism.v2 import atlas
    from prism.v2.labels import label_future
    from prism.v2.operators import execute
    models=restore_models(model_save)
    positions={(c["track"],c["system"]):(c,r) for c,a,r in sources}
    indexed={(r["track"],r["system"],r["origin"],r["family"]):r for r in rows}
    results=[]
    for site in registry:
        where=(site["record"]["track"],site["record"]["system"])
        origin=site["origin"]
        case,reg=positions[where]
        win=next(w for w in reg["risk"] if w["origin"]==origin)
        shared,replica,observed,stride=joint.rebuild_prefix(root,case,reg,win,protocol,layouts[where])
        ix=indices(shared)
        pending=[]
        chosen=[]
        for q in shared.projected.queries:
            if q.task.id not in win["tasks"].values():
                continue
            row=indexed[*where,origin,q.family]
            target=q.target[None]
            context=q.context[None]
            feats=descriptors(q,target,context,shared.bank,ix)
            maps,cost=histories(q,[observed],target,context,shared.bank,ix)
            outputs=list(generate(q,[row],maps,models,protocol,False))
            chosen.append(dict(row,features=feats[0].tolist()))
            pending.append((q,row,outputs))
        policy(chosen,selector_save)
        if any(r["choices"]!=indexed[*where,origin,r["family"]]["choices"] for r in chosen):
            raise ValueError("independent native policy replay failed")
        future=atlas.build_structure(replica,np.arange(origin+1,origin+protocol["horizon_frames"]+1)*stride)
        if coverage._tag(replica.path)!=case["xtc_stat"]:
            raise ValueError("native file changed during replay")
        checks=[]
        for q,row,outputs in pending:
            label=label_future(q.task,np.r_[q.target,execute(q.task.observable,future)],observed.n_frames-1)
            for name,paths,elapsed in outputs:
                scores=np.asarray([trial.score_ensembles(q.task,q.family,p[:,None],[label])[0,0] for p in paths])
                probes=np.asarray([p[0,0,[0,24,49]] for p in paths])
                delta=float(np.max(np.abs(scores-row["action_scores"][name])))
                probe_delta=float(np.max(np.abs(probes-row["path_checks"][name])))
                if delta>1e-10 or probe_delta>1e-10:
                    raise ValueError(f"native replay disagrees for {where}, {q.family}, {name}: {delta} {probe_delta}")
                checks.append(dict(family=q.family,action=name,seeds=len(paths),path_samples=len(paths[0][0]),
                                   max_score_delta=delta,max_trajectory_probe_delta=probe_delta))
        results.append(dict(record=site["record"],origin=origin,W=len(observed.xyz_nm),choices={
                r["family"]:r["choices"] for r in chosen},checks=checks))
    return results


def archive_gzip(name, value):
    with gzip.GzipFile(str(DEST/name),"wb",mtime=0) as stream:
        stream.write(json.dumps(value,separators=(",",":"),allow_nan=False).encode())


def run():
    cfg=read(DEST/"config.json")
    if cfg["source_sha256"]!=files() or (DEST/"summary.json").exists():
        raise ValueError("frozen code or protocol changed, or results already exist")
    begin=perf_counter()
    cases,protocol,folds,registry,_,_=joint.load_inputs(Namespace(**{k:BASE/n for k,n in STEMS.items()}))
    if folds!=cfg["folds"] or {k:v["common_origins"] for k,v in registry.items()}!=cfg["common_origins"]:
        raise ValueError("cohort or folds differ from frozen registration")
    root=Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
    training_args=[(root,c,a,protocol,r) for c,a,r in cases if c["track"]=="train"]
    with ProcessPoolExecutor(max_workers=4) as pool:
        training=[item for item,_ in pool.map(joint.project_case,training_args)]
    packed=train_windows(training)
    times={"load_and_prepare_train_s":perf_counter()-begin}
    tick=perf_counter()
    states,trained_rows={},[]
    for fold in sorted(set(folds.values())):
        allowed=[c for c,v in folds.items() if v!=fold]
        trained,saved=fit_models(packed,allowed)
        states[str(fold)]=dict(fit_clusters=sorted(allowed),models=saved)
        for shared in training:
            if folds[shared.projected.metadata["cluster"]]==fold:
                for row in evaluate(shared,None,trained,protocol,training=True):
                    trained_rows.append(dict(row,held_fold=fold))
        print("Completed fold",fold,"task windows",len(trained_rows),flush=True)
    if len(trained_rows)!=3*registry["train"]["common_origins"]:
        raise ValueError("missing cross-fitted utilities")
    selector=fit_selection(trained_rows)
    models,model_save=fit_models(packed,folds)
    times["folds_and_final_training_s"]=perf_counter()-tick
    fit=dict(config_sha256=coverage._digest(DEST/"config.json"),folds=states,selector=selector,models=model_save)
    write("fit.json",fit)
    archive_gzip("oof.json.gz",trained_rows)
    # Development evaluation starts after all model weights and policy decisions have been serialized.
    fit=read(DEST/"fit.json")
    selector=fit["selector"]
    models=restore_models(fit["models"])
    work=[((root,c,a,protocol,r),models,protocol) for c,a,r in cases if c["track"]!="train"]
    rows,layouts=[],{}
    tick=perf_counter()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for batch,layout in pool.map(development_job,work):
            where=(layout["record"]["track"],layout["record"]["system"])
            layouts[where]=layout
            rows.extend(batch)
    if len(rows)!=3*sum(v["common_origins"] for k,v in registry.items() if k!="train"):
        raise ValueError("missing denominator on independent development tracks")
    parent=BASE/"atlas_multitask_physical_torsion_v2.raw.json.gz"
    with gzip.open(parent,"rt") as stream:
        prior={controls._window_key(r):r for r in json.load(stream)["rows"]}
    if set(prior)!={controls._window_key(r) for r in rows}:
        raise ValueError("cannot compare historical control on different support")
    policy(rows,selector,prior)
    archive_gzip("raw.json.gz",dict(rows=rows,layouts=list(layouts.values())))
    times["development_s"]=perf_counter()-tick
    tick=perf_counter()
    replay=independent(root,cases,rows,layouts,protocol,fit["models"],selector,cfg["replay_origins"])
    write("replay.json",dict(checks=replay))
    times["independent_replay_s"]=perf_counter()-tick
    groups=summaries(rows)
    times["wall_seconds"]=perf_counter()-begin
    write("summary.json",dict(by_track=groups,times=times,training_windows=len(trained_rows),development_windows=len(rows),
        hashes={n:coverage._digest(DEST/n) for n in ("config.json","fit.json","raw.json.gz","oof.json.gz","replay.json")},
        archived_baselines={str(parent):coverage._digest(parent)},failures=[]))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run"))
    args=parser.parse_args()
    if args.stage=="freeze":
        freeze()
    else:
        run()
