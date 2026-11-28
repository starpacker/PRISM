"""Verify W/H separation against archived API code and frozen R1 dynamics on six independent ATLAS prefixes."""
import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time
import tomllib
import traceback
import types

import mdtraj as md
import numpy as np

from prism import data
from prism.v2 import atlas
from prism.v2.context_projector import candidate_indices, encode_context, propose_context
from prism.v2.labels import label_future
from prism.v2.operators import execute
from prism.v2.query_projector import project_query
from prism.v2.taskspec import parse_task
from scripts import v2_audit_atlas_multitask_descriptions as desc
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_multitask as joint
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_replay_atlas_context import restore_model, restore_ranker
from scripts.v2_replay_benchmark import task_for

ROOT = coverage.ROOT
BASE = Path("results/benchmark")
OUT = BASE / "atlas_observation_retention_v1"
WEIGHTS = BASE / "atlas_multitask_physical_torsion_v2.fit.json"
PREVIOUS = "c5f440022994513c7b4e8500825d97b9f4df239a"
MODULES = ("prism/v2/query_projector.py","prism/v2/context_projector.py")


def read(path):
    return json.loads(path.read_bytes())


def snapshot(name):
    return subprocess.check_output(["git","show",f"{PREVIOUS}:{name}"],cwd=ROOT)


def freeze():
    parents = [WEIGHTS, BASE/"atlas_multitask_physical_torsion_v2.replay.json",
               BASE/"atlas_multitask_physical_torsion_v2.config.json", BASE/"atlas_multitask_physical_torsion_v2.summary.json",
               BASE/"atlas_multitask_protocol_v1.config.json",BASE/"atlas_multitask_protocol_v1.coverage.json",
               BASE/"projector_atlas_r3_v1.config.json",controls.FROZEN_CONFIG]
    parents = {str(p):coverage._digest(p) for p in parents}
    replay=read(BASE/"atlas_multitask_physical_torsion_v2.replay.json")
    ref=read(BASE/"atlas_multitask_physical_torsion_v2.summary.json")
    protocol=read(BASE/"atlas_multitask_protocol_v1.config.json")
    if (replay["fit_sha256"]!=parents[str(WEIGHTS)] or replay["failures"] or ref["failures"] or
            ref["replay_sha256"]!=parents[str(BASE/"atlas_multitask_physical_torsion_v2.replay.json")]
            or protocol["t11_protocol"]["retained_history_frames"]!=[21]):
        raise ValueError("archived physical checkpoint or native replay registry mismatch")
    code_files = (*MODULES,"prism/v2/operators.py","prism/v2/taskspec.py","prism/v2/streaming_memory.py",
                  "prism/v2/dynamics.py","prism/v2/labels.py","scripts/v2_audit_atlas_retained_projection.py")
    coverage._write(OUT/"config.json",dict(schema="prism-observed-W-retained-H-audit-v1",parents=parents,
       code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
       code_sha256={p:coverage._digest(ROOT/p) for p in code_files},legacy_commit=PREVIOUS,
       legacy_sha256={n:sha256(snapshot(n)).hexdigest() for n in MODULES},
       prefixes=[dict(record=r["record"],origin=r["origin"]) for r in replay["results"]],
       sampled_history_frames=21,initial_observed_ns=2,sampled_dt_ns=.1,retained_frames=[1,2,21],prediction_ns=5,
       selection="all six pre-existing R2, R3 and unseen development native replay prefixes, two per track; no new model fitting",
       selector="R1-trained semantic utility ranker; public project API; original query-relative typed bank, forced one auxiliary",
       generator="Same R1 one-step transition, scale, innovation laws and decay for every H. Initialize its recurrent state "
                 "from only the returned physical suffix. The historical code comparator selects on W with its admitted "
                 "history budget, then explicitly discards all but the last H values before running the same kernel.",
       metrics="Signed-angle circular energy (T02), terminal event Brier (T04), equal weight on 49 onset leads (T11). "
               "Every original seeded H=21 pure-target score must be reproduced.",
       costs="Raw stored dimensions and byte counts, structural atoms/selection support, canonical serialized mapping bytes, "
             "encoded coordinates and actual recurrent-state scalars are distinct; measured projection and rollout wall seconds."))


def old_api():
    loaded=[]
    for path in MODULES:
        key="prism_retained_audit_archived_"+Path(path).stem
        mod=types.ModuleType(key)
        sys.modules[key]=mod
        exec(compile(snapshot(path),f"git:{PREVIOUS}:{path}","exec"),mod.__dict__)
        loaded.append(mod)
    # Point the historical selector at the exact historical binding it imported at its revision.
    loaded[1].project_query=loaded[0].project_query
    return loaded


def generated(checkpoint, family, group, scale, mapping, values, candidates, noise):
    target=controls.encode(family,values[:,0]/scale)
    route="target"
    encoded=target
    if mapping.dim==2:
        chosen=next(c for c in candidates if c.name==mapping.provenance["context_name"] and c.node==mapping.variables[1].node)
        route=trial.augmented_dynamics_label(chosen.node.op,operator_conditioned=True)
        encoded=np.column_stack((target,encode_context(values[:,1:],(chosen,))))
    model=restore_model(checkpoint[f"{group}:{route}"],controls.RIDGE)
    if model.observed_frames!=21:
        raise ValueError("weights differ from the trained 21-frame R1 checkpoint")
    model=replace(model,observed_frames=len(values))
    runs=[]
    tick=time.perf_counter()
    for normal in noise:
        z=model.generate_batch(encoded[None],normal[...,:encoded.shape[1]])
        runs.append(controls.decode(family,z[0,:,:,:target.shape[1]])*scale)
    return np.stack(runs),dict(runtime_state_scalars=model.cached_scalars,
        runtime_state_bytes=model.cached_scalars*encoded.itemsize,initial_encoded_scalars=encoded.size,
        encoded_dimension=encoded.shape[1],generate_decode_seconds=time.perf_counter()-tick)


def collect(cfg):
    protocol=read(BASE/"atlas_multitask_protocol_v1.config.json")["t11_protocol"]
    registration=read(BASE/"atlas_multitask_protocol_v1.coverage.json")["rows"]
    index=lambda r:(r["system"],r["replica"],r["track"])
    cases={index(r):r for name in (controls.FROZEN_CONFIG,BASE/"projector_atlas_r3_v1.config.json")
           for r in read(name)["cases"]}
    reg={index(r["record"]):r for r in registration}
    parent=read(BASE/"atlas_multitask_physical_torsion_v2.replay.json")
    weights=read(WEIGHTS)
    ranker=restore_ranker(weights["rankers"]["learned"])
    old_query,old_context=old_api()
    legacy_ranker=old_context.GainRanker(**vars(ranker))
    root=Path(tomllib.loads((ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
    outputs={}
    rows=[]
    costs=[]
    for site,prefix in enumerate(cfg["prefixes"]):
        key=index(prefix["record"]); origin=prefix["origin"]
        case,registered=cases[key],reg[key]
        ref_row=next(v for v in parent["results"] if index(v["record"])==key and v["origin"]==origin)
        win=next(w for w in registered["risk"] if w["origin"]==origin)
        pdb=root/case["pdb"]
        replica=data.inspect_atlas(pdb,case["replica"])
        if (coverage._digest(pdb)!=case["pdb_sha256"] or coverage._tag(replica.path)!=case["xtc_stat"]
                or sha256(replica.sequence.encode()).hexdigest()!=case["seq_hash"]):
            raise ValueError("changed source trajectory")
        hop=round(.1/replica.dt_ns)
        if not np.isclose(hop*replica.dt_ns,.1,rtol=0,atol=1e-10):
            raise ValueError("illegal native stride")
        ids=np.arange(origin-20,origin+1)*hop
        observed=atlas.build_structure(replica,ids)
        static=replace(observed,xyz_nm=md.load_pdb(str(pdb)).xyz.astype(float))
        local={r["task"]["id"]:r for r in case["queries"]}
        pending=[]
        for family,name in win["tasks"].items():
            if family=="T11":
                task=task_for(protocol,0,registered["n_ca"],300)
                group="gyration"
                if registered["target_atoms"] != observed.n_atoms:
                    raise ValueError("registered global target has a different number of atoms")
                expected=tuple(range(observed.n_atoms))
            else:
                task=parse_task(local[name]["task"]);group=local[name]["kind"] if family=="T02" else "distance"
                expected=tuple(sorted(local[name]["atom_indices"]))
            if task.id!=name or task.protocol.history_frames!=21:
                raise ValueError("registered query or observable window differs")
            scale=task.prediction.threshold if family=="T11" else 1.
            old_bound=old_query.project_query(task,observed)
            old_mapping,old_values=legacy_ranker.project(task,static,observed,allow_stop=False,bank="typed",semantic=True)
            bound=project_query(task,observed)
            default_mapping,default_values=ranker.project(task,static,observed,allow_stop=False,bank="typed",semantic=True)
            if (bound.mapping.hash!=old_bound.mapping.hash or bound.atom_indices!=expected or not np.array_equal(bound.values,old_bound.values)
                    or default_mapping.hash!=old_mapping.hash or not np.array_equal(default_values,old_values)):
                raise ValueError("implicit full retention changed the old licensed API")
            pool=propose_context(static,bound,expanded=True)
            candidates=tuple(pool[i] for i in candidate_indices(pool,"typed")
                             if bound.mapping.n_nodes+pool[i].node.n_nodes<=task.budget.max_program_nodes)
            selector_support=set(expected).union(*(c.atoms for c in candidates))
            legacy={"exact":(old_bound.mapping,old_bound.values),"learned":(old_mapping,old_values)}
            seed_values,blocks=joint.seeds_and_blocks(family,protocol)
            identity=controls._window_key(dict(prefix["record"],origin=origin,query=name))
            encoded_dim=2 if family=="T02" else 1
            noise=[trial.forecast_innovations(trial.forecast_seed_keys([identity]),seed,50,encoded_dim+1,blocks) for seed in seed_values]
            for h in cfg["retained_frames"]:
                limited=parse_task(dict(task.raw,budget=dict(task.raw.get("budget",{}),max_history_ns=(h-1)*.1)))
                alias,_=desc.equivalent(limited,family,static)
                for policy in ("exact","learned"):
                    tick=time.perf_counter()
                    if policy=="exact":
                        b=project_query(limited,observed,retained_frames=h)
                        mapping,vals=b.mapping,b.values
                        if b.atom_indices!=expected or b.required_coordinate_scalars!=h*len(expected)*3:
                            raise ValueError("exact physical budget differs")
                    else:
                        mapping,vals=ranker.project(limited,static,observed,retained_frames=h,allow_stop=False,bank="typed",semantic=True)
                    elapsed=time.perf_counter()-tick
                    if policy=="exact":
                        other=project_query(alias,observed,retained_frames=h)
                        alias_mapping,alias_values=other.mapping,other.values
                    else:
                        alias_mapping,alias_values=ranker.project(alias,static,observed,retained_frames=h,allow_stop=False,bank="typed",semantic=True)
                    before,all_values=legacy[policy]
                    support=desc.atom_support(mapping)
                    if (mapping.hash!=before.hash or support!=desc.atom_support(before)
                            or support!=desc.atom_support(alias_mapping) or limited.hash==alias.hash
                            or desc.atom_support(alias_mapping)[0]!=expected or not np.array_equal(vals,alias_values)
                            or not np.array_equal(vals,all_values[-h:]) or not vals.flags.owndata or vals.flags.writeable):
                        raise ValueError("new projection changed support, physically retained suffix or equated descriptions")
                    if (mapping.provenance["observed_frames"]!=21 or mapping.provenance["retained_frames"]!=h
                            or vals.shape!=(h,mapping.dim) or vals.size!=h*mapping.dim):
                        raise ValueError("wrong static memory contract")
                    traces,run_cost=generated(weights["models"],family,group,scale,mapping,vals,candidates,noise)
                    prior,_=generated(weights["models"],family,group,scale,before,all_values[-h:].copy(),candidates,noise)
                    if not np.array_equal(traces,prior):
                        raise ValueError("generated trajectory differs from cropped legacy physical coordinates")
                    name_key=f"prefix{site}_{family}_{policy}_H{h}"
                    outputs[name_key]=traces
                    outputs[name_key+"_initial"]=vals
                    selected_atoms=set(support[0])|set(support[1])
                    serialization=json.dumps(asdict(mapping),sort_keys=True,separators=(",",":"),allow_nan=False).encode()
                    row=dict(prefix=site,record=prefix["record"],origin=origin,family=family,query=task.id,
                        policy=policy,H=h,W_frames=21,W_ns=2.,retained_span_ns=(h-1)*.1,d=mapping.dim,dH=vals.size,
                        physical_history_bytes=vals.nbytes,mapping_hash=mapping.hash,task_sha256=limited.hash,
                        alias_sha256=alias.hash,mapping_json_bytes=len(serialization),selected_atoms=sorted(selected_atoms),
                        support_bits=mapping.support_bits,nodes=mapping.n_nodes,allowed_nodes=limited.budget.max_program_nodes,
                        supplied_initial_cartesian_scalars=observed.xyz_nm.size,static_reference_scalars=static.xyz_nm.size,
                        mapped_suffix_cartesian_scalars=h*3*len(selected_atoms),
                        dynamic_selection_support_scalars=3*(21*len(selector_support) if policy=="learned" else h*len(selected_atoms)),
                        dynamic_selection_candidates=len(candidates) if policy=="learned" else 0,
                        runtime_state_scalars=run_cost["runtime_state_scalars"],runtime_state_bytes=run_cost["runtime_state_bytes"],
                        initial_encoded_scalars=run_cost["initial_encoded_scalars"],encoded_dimension=run_cost["encoded_dimension"],
                        result_key=name_key,seed_values=seed_values,paths_per_seed=traces.shape[1],forecast_steps=50,
                        output_sha256=sha256(traces.tobytes()).hexdigest(),source_observed_indices=ids.tolist(),
                        max_legacy_path_difference=0.,max_alias_coordinate_difference=0.)
                    pending.append((row,task,vals[-1,0],ref_row))
                    costs.append(dict(result_key=name_key,project_seconds=elapsed,generate_decode_seconds=run_cost["generate_decode_seconds"]))
            # Limiting the visible protocol below the supplied data must fail even for H=1.
            short=replace(task,protocol=replace(task.protocol,observed_history_ns=1.9))
            for fn in (lambda:project_query(short,observed,retained_frames=1),
                       lambda:ranker.project(short,static,observed,retained_frames=1)):
                try:
                    fn()
                except ValueError as e:
                    if "observation window" not in str(e): raise
                else:
                    raise ValueError("future-frame permission check did not reject oversized observation")
        # This is the first read after the origin. No future coordinate is held during selection or generation above.
        future=atlas.build_structure(replica,np.arange(origin+1,origin+51)*hop)
        for row,task,anchor,ref_row in pending:
            truth=execute(task.observable,future)
            label=label_future(task,np.r_[anchor,truth],0)
            scores=[float(trial.score_ensembles(task,row["family"],paths[None,None],[label])[0,0])
                    for paths in outputs[row["result_key"]]]
            row["seeded_scores"]=scores
            if row["policy"]=="exact" and row["H"]==21:
                old_scores=next(t["seeded"]["target_stream"] for t in ref_row["tasks"] if t["family"]==row["family"])
                if not np.allclose(scores,old_scores,atol=1e-12,rtol=0):
                    raise ValueError(f"frozen pure-target scores changed: {scores} vs {old_scores}")
                row["parent_score_max_delta"]=float(np.abs(np.array(scores)-old_scores).max())
            rows.append(row)
        if coverage._tag(replica.path)!=case["xtc_stat"]:
            raise ValueError("changed source during scoring")
    return rows,outputs,costs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","run","verify"))
    args=p.parse_args()
    if args.stage=="freeze":
        freeze()
        return
    config_path=OUT/"config.json"
    cfg=read(config_path)
    if (any(coverage._digest(Path(p))!=h for p,h in cfg["parents"].items()) or
            any(coverage._digest(ROOT/p)!=h for p,h in cfg["code_sha256"].items()) or
            any(sha256(snapshot(p)).hexdigest()!=h for p,h in cfg["legacy_sha256"].items())):
        raise ValueError("frozen dependency or historical API source changed")
    try:
        rows,arrays,costs=collect(cfg)
        if len(rows)!=108:
            raise ValueError("6 prefixes x 3 tasks x 3 budgets x 2 policies required")
        times={k:sum(r[k] for r in costs) for k in ("project_seconds","generate_decode_seconds")}
        metrics=defaultdict(list)
        for r in rows:
            key=f"{r['record']['track']}/{r['family']}/{r['policy']}/H{r['H']}"
            metrics[key].append(float(np.mean(r["seeded_scores"])))
        result=dict(config_sha256=coverage._digest(config_path),cases=len(cfg["prefixes"]),task_cases=18,
            projected_histories=len(rows),generated_seeded_ensembles=3*len(rows),
            generated_scalar_leads=sum(r["paths_per_seed"]*50*3 for r in rows),
            rejected_oversized_observations=36,verified_parent_seed_scores=54,
            track_task_policy_mean={k:float(np.mean(v)) for k,v in metrics.items()},
            performance_scope="Two diagnostic replay prefixes per development track; fixed fitted weights at all H.")
        if args.stage=="run":
            with (OUT/"paths.npz").open("xb") as handle:
                np.savez_compressed(handle,**arrays)
            coverage._write(OUT/"raw.json",dict(rows=rows,costs=costs))
            coverage._write(OUT/"summary.json",dict(result,**times,raw_sha256=coverage._digest(OUT/"raw.json"),
                paths_sha256=coverage._digest(OUT/"paths.npz"),failures=[]))
        else:
            summary=read(OUT/"summary.json")
            if (summary["paths_sha256"]!=coverage._digest(OUT/"paths.npz") or summary["raw_sha256"]!=coverage._digest(OUT/"raw.json")
                    or any(summary[k]!=v for k,v in result.items()) or read(OUT/"raw.json")["rows"]!=json.loads(json.dumps(rows))):
                raise ValueError("independent API, costs denominators or scores disagree on re-extraction")
            with np.load(OUT/"paths.npz",allow_pickle=False) as previous:
                if set(previous.files)!=set(arrays) or any(not np.array_equal(arrays[k],previous[k]) for k in arrays):
                    raise ValueError("seeded coordinate paths differ")
            coverage._write(OUT/"replay.json",dict(summary_sha256=coverage._digest(OUT/"summary.json"),
                exact_arrays=len(arrays),exact_seeded_ensembles=3*len(rows),exact_sampled_leads=result["generated_scalar_leads"],failures=[]))
    except Exception:
        coverage._write(OUT/f"{args.stage}_failure_{time.time_ns()}.json",dict(traceback=traceback.format_exc(),
              config_sha256=coverage._digest(config_path)))
        raise


if __name__=="__main__":
    main()
