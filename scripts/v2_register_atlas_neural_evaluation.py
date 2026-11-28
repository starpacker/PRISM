"""Freeze four-task common development prefixes and their independently addressable scoring data."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
import subprocess
import time
import tomllib

import numpy as np

from prism.v2 import atlas
from prism.v2.labels import label_future,circular_initial_core
from prism.v2.operators import execute
from prism.v2.taskspec import parse_task
from scripts import v2_audit_atlas_physical_torsion as archive
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_rotamer as rot
from scripts import v2_benchmark_atlas_shared_kernel as kernel
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_evaluate_atlas_cluster_scaling as scaling
from scripts import v2_replay_t03_taskspec as circular

BASE=Path("results/benchmark")
DEST=BASE/"atlas_neural_memory_eval_v1"
JOINT=BASE/"atlas_multitask_foldwise_t11_v1"
SPACETIME=BASE/"atlas_equal_space_time_v1"
NOISE=BASE/"atlas_shared_noise_v1"
CONTEXT=BASE/"atlas_t03_context_v1"
ROT=circular.SOURCE
SPEC=circular.DEFAULT_OUT
FIELDS=("system","cluster","replica","track","query","origin")
FAMILIES=("T02","T03","T04","T11")
read=circular.json_file
digest=circular.digest


def checked_directory(prefix,field):
    summary=read(prefix/"summary.json")
    if summary["failures"]:
        raise ValueError(f"failed parent {prefix}")
    files={str(prefix/name):h for name,h in summary[field].items()}
    if any(digest(Path(p))!=v for p,v in files.items()):
        raise ValueError(f"changed parent {prefix}")
    return {**files,str(prefix/"summary.json"):digest(prefix/"summary.json")}


def baseline_sources():
    cases,protocol,reference,parents=kernel.sources()
    parents.update(scaling.direct_controls(reference))
    for prefix in (JOINT,SPACETIME):
        full,_=archive.checked_run(prefix)
        for row in full["rows"]:
            key=controls._window_key(row)
            r=reference[key]
            if r.get("event_lead")!=row.get("event_lead") or abs(r["scores"]["target_history_var"]-row["scores"]["target_history_var"])>1e-12:
                raise ValueError("different physical score or label in space control")
            terms=(("fixed_aux","space_rolling_fixed"),("from_"+r["family"],"space_rolling_rank"),
                   ("learned_stop","space_rolling_stop"),("target_stream","rolling_target")) if prefix==JOINT else (
                     ("fixed_memory","fixed_temporal"),("prefix_gate","space_time_gate"),("fixed_space","fixed_space"))
            r["scores"].update((new,row["scores"][old]) for old,new in terms)
        parents.update({str(prefix.with_suffix(s)):digest(prefix.with_suffix(s)) for s in (".summary.json",".raw.json.gz")})
    parents.update(checked_directory(NOISE,"hashes"))
    for row in rot.packed_read(NOISE/"raw.json.gz"):
        k=controls._window_key(row)
        reference[k]["scores"]["linear_typed_noise"]=row["scores"]["shared_drift_family_noise"]
    parents.update(checked_directory(CONTEXT,"source_hashes"))
    parents.update(checked_directory(ROT,"source_hashes"))
    parents.update(checked_directory(SPEC,"input_output_sha256"))
    contexts={tuple(r["key"]):r for r in rot.packed_read(CONTEXT/"raw.json.gz")["rows"]}
    old={controls._window_key(r):r for r in rot.packed_read(ROT/"raw.json.gz")["rows"]}
    observations={controls._window_key(r):r for r in rot.packed_read(ROT/"forecast.json.gz")["rows"]
                  if r["initial_basin"] is not None}
    programs={tuple(s[k] for k in FIELDS[:-1]):s for s in read(SPEC/"config.json")["sites"]}
    if not(len(old)==len(contexts)==len(observations)==2961) or old.keys()!=observations.keys() or len(programs)!=222:
        raise ValueError("inconsistent original rotamer or task description cohort")
    return cases,protocol,reference,contexts,old,observations,programs,parents


def store_window(case,task,family,kind,scale,origin,theta,old_scores,expected_lead,inputs,targets,programs):
    prefix=theta[origin-20:origin+1]
    future=theta[origin+1:origin+51]
    label=label_future(task,np.r_[prefix,future],20)
    lead=label.event_frame-label.start if label.event else None
    if len(prefix)!=21 or len(future)!=50 or lead!=expected_lead:
        raise ValueError("physical grid or primary score label changed")
    key={k:case[k] for k in FIELDS[:4]}
    key.update(query=task.id,origin=int(origin))
    programs[task.hash]=task.raw
    inputs.append(dict(key,task_sha256=task.hash,family=family,kind=kind,physical_scale=scale,prefix=prefix.tolist()))
    targets.append(dict(key,family=family,event_lead=lead,future=future.tolist(),scores=old_scores))


def enroll(dest):
    began=time.perf_counter()
    cases,protocol,reference,context,rotamer,observations,sites,parents=baseline_sources()
    common={controls._case_key(c):(c,r) for c,r in cases if c["track"]!="train"}
    raw_cases=[c for c in read(ROT/"config.json")["cases"] if c["track"]!="train"]
    grouped=defaultdict(list)
    for k,r in rotamer.items():
        grouped[k[:4]].append((k,r))
    root=Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
    inputs,targets,programs=[],[],{}
    retain=("persistence","train_climatology","target_history_var","target_stream","hgb_ema_rms3","direct_hgb",
            "hgb21_cdf","hgb3_cdf","rolling_memory","space_rolling_fixed","space_rolling_rank","space_rolling_stop",
            "rolling_target","space_time_gate","fixed_temporal","fixed_space","linear_typed_noise")
    for case in raw_cases:
        native,stride=kernel.geometry(root,case)
        sampled=atlas.build_structure(native,np.arange(0,native.n_frames,stride))
        case_key=controls._case_key(case)
        if case_key in common:
            local,registry=common[case_key]
            if any(case[k]!=local[k] for k in ("pdb_sha256","xtc_stat","seq_hash")):
                raise ValueError("different source on intersecting development cohort")
            schedule=defaultdict(list)
            for w in registry["risk"]:
                if w["tasks"]:
                    for q in w["tasks"].values():
                        schedule[q].append(w["origin"])
            for family,kind,task,scale in kernel.descriptors(local,protocol,int(np.count_nonzero(sampled.atom_name=="CA"))):
                starts=schedule.pop(task.id,[])
                if not starts:
                    continue
                theta=execute(task.observable,sampled)
                for origin in starts:
                    original=reference.pop((*case_key,task.id,origin))
                    scores={n:original["scores"][n] for n in retain if n in original["scores"]}
                    store_window(case,task,family,kind,scale,origin,theta,scores,original.get("event_lead"),inputs,targets,programs)
            if schedule:
                raise ValueError("uncovered joint native queries")
        by_site={q["id"]:q for q in case["queries"]}
        traces={name:rot.read_trace(sampled,q)[0] for name,q in by_site.items()}
        for k,r in grouped.pop(case_key,[]):
            site=sites[k[:-1]]
            task=parse_task(site["dsl"])
            q,origin=k[-2:]
            theta=traces[q]
            prefix=theta[origin-20:origin+1]
            scored=context.pop((case["system"],case["replica"],origin,q))
            if (site["task_sha256"]!=task.hash or site["atom_indices"]!=by_site[q]["atom_indices"]
                    or not np.array_equal(prefix,observations[k]["prefix"]) or not np.array_equal(theta[origin+1:origin+51],r["future_rad"])
                    or circular_initial_core(task,prefix)!=r["initial_basin"] or scored["event"]!=(r["event_lead"] is not None)):
                raise ValueError("changed circular program, atoms, eligibility or future")
            scores={n:v["onset_brier"] for n,v in scored["scores"].items()}
            if any(abs(scores[n]-v["onset_brier"])>1e-12 for n,v in r["scores"].items()):
                raise ValueError("changed strong rotamer control")
            store_window(case,task,"T03","chi1",1.,origin,theta,scores,r["event_lead"],inputs,targets,programs)
        if coverage._tag(native.path)!=case["xtc_stat"]:
            raise ValueError("changed native development source")
    counts=Counter(r["family"] for r in inputs)
    if reference or context or grouped or counts!={"T02":962,"T03":2961,"T04":962,"T11":962}:
        raise ValueError("different scoring denominator")
    config=dict(schema="prism-neural-four-family-development-v1",parents=parents,metric_rows=counts,arms=[
        "four_one","four_multi","four_markov","three_multi","frozen_linear"], geometry="native development replay into disjoint observed/target archives",
        observation="21 physical observations at 0.1 ns, independent sample noise, 50 future steps",
        sample_seeds={f:list(rot.SEEDS if f=="T03" else kernel.joint.seeds_and_blocks(f,protocol)[0]) for f in FAMILIES},
        draws={f:32 if f=="T03" else kernel.trial.SAMPLES*kernel.joint.seeds_and_blocks(f,protocol)[1] for f in FAMILIES},
        primary=dict(T02="circular energy",T03="49-lead circular first-passage CDF Brier",T04="event Brier",T11="49-lead expansion CDF Brier"),
        statistics="mean sample seeds inside window, then mean matched training seeds, then mean windows per system, then equal sequence clusters by role; 5000 paired cluster draws; report each training seed",
        replay="one predeclared lexicographically first identity per family and track, fresh prefix and exact same seeded ensembles",
        train_seeds="all three seeds of all four frozen learned arms; three_multi has no T03 training",
        bootstrap_seed=controls.BOOTSTRAP_SEED,source_sha256=digest(Path(__file__)),
        code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),elapsed_s=time.perf_counter()-began)
    coverage._write(dest/"config.json",config)
    rot.packed_write(dest/"prefixes.json.gz",dict(programs=programs,rows=inputs,config_sha256=digest(dest/"config.json")))
    rot.packed_write(dest/"targets.json.gz",dict(rows=targets,config_sha256=digest(dest/"config.json")))
    coverage._write(dest/"registry.json",dict(hashes={p:digest(dest/p) for p in ("config.json","prefixes.json.gz","targets.json.gz")},failures=[]))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=DEST)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if any((args.out/p).exists() for p in ("config.json","prefixes.json.gz","targets.json.gz","registry.json")):
        raise FileExistsError(args.out)
    enroll(args.out)
