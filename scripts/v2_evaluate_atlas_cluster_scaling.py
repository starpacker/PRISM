"""Evaluate frozen nested R1 fits on the unchanged 962 triple-task development origins."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import tomllib
import traceback

import numpy as np

from prism.v2 import atlas, dynamics
from prism.v2.labels import label_future
from prism.v2.operators import execute
from scripts import v2_audit_atlas_physical_torsion as archives
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_multitask as joint
from scripts import v2_benchmark_atlas_shared_kernel as kernel
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_fit_atlas_cluster_scaling as fitting
from scripts import v2_register_atlas_cluster_scaling as registration

DIRECT = registration.BASE/"atlas_t11_onset_memory_v1"
FIXED = ("persistence","train_climatology","target_history_var","target_stream","rolling_memory",
         "direct_hgb","hgb_ema_rms3","hgb3_cdf","hgb21_cdf","legacy_var21")
FAMILIES = kernel.FAMILIES


def read(path):
    return json.loads(path.read_bytes())


def pathhash(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def models_from(state):
    return {arm:{g:fitting.restore(v,arm.startswith("ema1ns")) for g,v in groups.items()}
            for arm,groups in state["parameters"].items()}


def forecast(models, kind, task, family, prefix, scale, identities, protocol, timings):
    encoded = controls.encode(family,prefix/scale)
    if encoded.ndim!=3 or encoded.shape[1]!=21 or task.horizon_frames!=50:
        raise ValueError("forecast requires the registered 21-frame observed coordinates")
    seeds,blocks=joint.seeds_and_blocks(family,protocol)
    keys=trial.forecast_seed_keys(identities)
    group=fitting.group_of(family,kind)
    d=encoded.shape[-1]
    for index,seed in enumerate(seeds):
        tick=time.perf_counter()
        noise=trial.forecast_innovations(keys,seed,task.horizon_frames,d+1,blocks)[...,:d]
        timings["sample_common_innovations"]+=time.perf_counter()-tick
        for arm,groups in models.items():
            model=groups[group]
            tick=time.perf_counter()
            sampled=(model.generate_batch(encoded,noise) if arm.startswith("ema1ns")
                     else dynamics.generate_batch(model,encoded,noise))
            paths=controls.decode(family,sampled)*scale
            timings[arm]+=time.perf_counter()-tick
            yield arm,index,paths


def direct_controls(reference):
    rows,_=archives.checked_run(DIRECT)
    by_key={controls._window_key(row):row for row in rows}
    if {k for k,r in reference.items() if r["family"]=="T11"}!=by_key.keys():
        raise ValueError("direct first-passage baseline denominator changed")
    for k,row in by_key.items():
        old=reference[k]
        if (old["event_lead"]!=row["event_lead"] or
                abs(old["scores"]["target_history_var"]-row["scores"]["target_history_var"])>1e-12):
            raise ValueError("T11 strong baseline identity, label, or control changed")
        old["scores"].update((n,row["scores"][n]) for n in ("hgb21_cdf","hgb3_cdf"))
    return {str(DIRECT.with_suffix(suffix)):coverage._digest(DIRECT.with_suffix(suffix))
            for suffix in (".summary.json",".raw.json.gz",".fit.json",".config.json",".replay.json")}


def start_records(source,keys,family,labels,prefix,task):
    result=[]
    for i,k in enumerate(keys):
        old=source[k]
        label=labels[i]
        lead=label.event_frame-label.start if label.event else None
        if old["family"]!=family or (family!="T02" and "event_lead" not in old) or old.get("event_lead")!=lead:
            raise ValueError("source labels changed")
        r={field:old[field] for field in ("system","cluster","replica","track","query","family","kind","origin")}
        r["event_lead"]=lead
        scores={n:float(old["scores"][n]) for n in FIXED if n in old["scores"] and n!="legacy_var21"}
        if family=="T02":
            score=float(np.mean(2*np.abs(np.sin((prefix[i,-1]-label.values)/2))))
        elif family=="T04":
            score=float(label.event)
        else:
            score=float(np.mean(np.arange(1,task.horizon_frames)>=(lead if lead is not None else task.horizon_frames)))
        if abs(score-scores["persistence"])>1e-12:
            raise ValueError("native persistence does not reproduce the frozen observation and label")
        result.append(dict(r,scores=scores,seeded={},path_sha256={}))
    return result


def probe_keys(reference):
    chosen={}
    for k in sorted(reference):
        row=reference[k]
        pair=row["track"],row["family"]
        chosen.setdefault(pair,k)
    if len(chosen)!=9:
        raise ValueError("missing replay cell")
    return {k:i for i,(_,k) in enumerate(sorted(chosen.items()))}


def probe_id(index,arm,seed):
    return f"p{index}_{arm}_{seed}"


def evaluate(root,cases,protocol,state,reference):
    all_rows,saved={},{}
    selected=probe_keys(reference)
    models=models_from(state)
    timings=defaultdict(float)
    opened=0
    for case,registered in cases:
        schedule=defaultdict(list)
        for w in registered["risk"]:
            if w["tasks"]:
                for name in w["tasks"].values():
                    schedule[name].append(w["origin"])
        if not schedule:
            continue
        tick=time.perf_counter()
        traces=list(kernel.projections(root,case,protocol))
        timings["evaluation_projection"]+=time.perf_counter()-tick
        opened+=1
        for family,kind,task,scale,theta in traces:
            origins=schedule.pop(task.id,[])
            if not origins:
                continue
            keys=[(*controls._case_key(case),task.id,o) for o in origins]
            prefix=theta[np.asarray(origins)[:,None]+np.arange(-20,1)]
            labels=[label_future(task,theta,o) for o in origins]
            batch=start_records(reference,keys,family,labels,prefix,task)
            for arm,seed,paths in forecast(models,kind,task,family,prefix,scale,keys,protocol,timings):
                tick=time.perf_counter()
                scores=trial.score_ensembles(task,family,paths[:,None],labels)[:,0]
                for i,k in enumerate(keys):
                    batch[i]["seeded"].setdefault(arm,[]).append(float(scores[i]))
                    batch[i]["path_sha256"].setdefault(arm,[]).append(pathhash(paths[i]))
                    if k in selected:
                        saved[probe_id(selected[k],arm,seed)]=paths[i].copy()
                timings["scores_and_hashes"]+=time.perf_counter()-tick
            for k,row in zip(keys,batch,strict=True):
                if k in all_rows:
                    raise ValueError("duplicated development origin")
                row["scores"].update({arm:float(np.mean(v)) for arm,v in row["seeded"].items()})
                all_rows[k]=row
        if schedule:
            raise ValueError("missed registered task on native source")
    if all_rows.keys()!=reference.keys() or len(saved)!=len(models)*3*9:
        raise ValueError("incomplete registered evaluation")
    return list(all_rows.values()),saved,dict(timings),opened


def replay(root,cases,protocol,state,rows,saved):
    source={controls._window_key(r):r for r in rows}
    selected=probe_keys(source)
    indexed={controls._case_key(c):c for c,_ in cases}
    models=models_from(state)
    diagnostics=[]
    for k,index in sorted(selected.items(),key=lambda t:t[1]):
        old=source[k]
        case=indexed[controls._case_key(old)]
        rep,stride=kernel.geometry(root,case)
        origin=old["origin"]
        observed=atlas.build_structure(rep,(np.arange(-20,1)+origin)*stride)
        ca=int(np.count_nonzero(observed.atom_name=="CA"))
        family,kind,task,scale=next(v for v in kernel.descriptors(case,protocol,ca) if v[2].id==old["query"])
        prefix=execute(task.observable,observed)
        # Materialize every generated path before opening the matching future for verification.
        paths=list(forecast(models,kind,task,family,prefix[None],scale,[k],protocol,defaultdict(float)))
        truth=atlas.build_structure(rep,(np.arange(1,51)+origin)*stride)
        label=label_future(task,np.r_[prefix[-1],execute(task.observable,truth)],0)
        delta=score_delta=0.
        exact=0
        for arm,seed,p in paths:
            archive=saved[probe_id(index,arm,seed)]
            if old["path_sha256"][arm][seed]!=pathhash(archive):
                raise ValueError("probe raw path hash changed")
            exact+=int(pathhash(p[0])==pathhash(archive))
            diff=(np.angle(np.exp(1j*(p[0]-archive))) if family=="T02" else p[0]-archive)
            delta=max(delta,float(np.abs(diff).max()))
            score_delta=max(score_delta,abs(trial.score_ensembles(task,family,p[:,None],[label]).item()-old["seeded"][arm][seed]))
        if delta>1e-10 or score_delta>1e-12 or coverage._tag(rep.path)!=case["xtc_stat"]:
            raise ValueError("native single-prefix replay differs from batch")
        diagnostics.append(dict(key=list(k), track=old["track"], family=family, exact=exact,seeded_ensembles=len(paths),
                                max_physical_delta=delta,max_score_delta=score_delta))
    return diagnostics


def contrasts(scores):
    result={}
    for track,by_family in scores.items():
        result[track]={}
        for family in FAMILIES:
            methods=by_family[family]
            pairs=[]
            addon={"T04":("hgb_ema_rms3","direct_hgb"),"T11":("hgb21_cdf","hgb3_cdf")}.get(family,())
            for model in ("ema1ns","var21"):
                for exposure in ("equal_total","equal_cluster"):
                    a,b,c=(fitting.arm_name(n,exposure,model) for n in registration.SIZES)
                    pairs.extend(((b,a),(c,b),(c,a)))
                    for arm in (a,b,c):
                        pairs.extend((arm,other) for other in ("target_history_var","target_stream","persistence",*addon))
                for size in (60,120):
                    pairs.append((fitting.arm_name(size,"equal_cluster",model),fitting.arm_name(size,"equal_total",model)))
            for size,ex in fitting.SETTINGS:
                pairs.append((fitting.arm_name(size,ex,"ema1ns"),fitting.arm_name(size,ex,"var21")))
            n=methods["persistence"]["clusters"]
            rng=np.random.default_rng(controls.BOOTSTRAP_SEED)
            draws=rng.integers(n,size=(5000,n))
            cell={}
            for lhs,rhs in dict.fromkeys(pairs):
                d=np.subtract(methods[lhs]["cluster_scores"],methods[rhs]["cluster_scores"])
                cell[lhs+"-"+rhs]=dict(mean=float(d.mean()),ci95=np.quantile(d[draws].mean(axis=1),[.025,.975]).tolist())
            result[track][family]=cell
    return result


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("evaluate","verify"))
    parser.add_argument("--out",type=Path,default=registration.OUT)
    args=parser.parse_args()
    dest=args.out
    config,fit=read(dest/"config.json"),read(dest/"fit.json")
    cases,protocol,reference,_=kernel.sources()
    dev=[(c,r) for c,r in cases if c["track"]!="train"]
    if (fit["config_sha256"]!=coverage._digest(dest/"config.json") or fit["training_sha256"]!=coverage._digest(dest/"training.json")
            or any(coverage._digest(Path(k))!=v for k,v in (config["parents"]|fit["code_sha256"]).items())
            or Counter(r["track"] for r in reference.values())!=config["development_rows_by_role"]):
        raise ValueError("different training fit, inputs, or denominator")
    extra=direct_controls(reference)
    root=Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
    raw,probe,log=dest/"raw.json.gz",dest/"replay_paths.npz",dest/"evaluation.json"
    start=time.perf_counter()
    try:
        if args.stage=="evaluate":
            if any(p.exists() for p in (raw,probe,log)):
                raise FileExistsError(dest)
            rows,saved,timings,native=evaluate(root,dev,protocol,fit,reference)
            with raw.open("xb") as f, gzip.GzipFile(fileobj=f,mode="wb",mtime=0) as z:
                z.write(json.dumps(rows,separators=(",",":"),allow_nan=False).encode())
            with probe.open("xb") as f:
                np.savez_compressed(f,**saved)
            coverage._write(log,dict(config_sha256=coverage._digest(dest/"config.json"),fit_sha256=coverage._digest(dest/"fit.json"),
                raw_sha256=coverage._digest(raw),probe_sha256=coverage._digest(probe),opened_cases=native,
                timings_s=timings,elapsed_s=time.perf_counter()-start,extra_control_parents=extra,
                code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                code_sha256=coverage._digest(Path(__file__))))
        else:
            record=read(log)
            if record["raw_sha256"]!=coverage._digest(raw) or record["probe_sha256"]!=coverage._digest(probe) or extra!=record["extra_control_parents"]:
                raise ValueError("evaluation artifacts or independent controls changed")
            with gzip.open(raw,"rt") as f:
                rows=json.load(f)
            with np.load(probe,allow_pickle=False) as saved:
                checks=replay(root,dev,protocol,fit,rows,saved)
            coverage._write(dest/"replay.json",dict(evaluation_sha256=coverage._digest(log),rows=checks,failures=[]))
            scores=controls.summarize(rows)
            macro={track:{fam:values[fam] for fam in FAMILIES} for track,values in scores.items()}
            coverage._write(dest/"summary.json",dict(evaluation_sha256=coverage._digest(log),replay_sha256=coverage._digest(dest/"replay.json"),
                scores=macro,paired=contrasts(macro),windows=len(rows),verify_and_stats_s=time.perf_counter()-start,failures=[]))
    except Exception:
        failure=dest/f"{args.stage}.failure.json"
        if not failure.exists():
            coverage._write(failure,dict(error=traceback.format_exc(),elapsed_s=time.perf_counter()-start))
        raise
    print(dest,args.stage,flush=True)


if __name__=="__main__":
    main()
