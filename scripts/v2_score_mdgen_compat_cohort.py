"""Compare the separately labeled 643-residue compatibility ensemble and the preregistered physical forecasts."""
import argparse
from pathlib import Path
import subprocess
import time

import numpy as np

from prism import data
from prism.v2 import operators
from scripts import v2_compare_mdgen_atlas as comparison
from scripts import v2_run_mdgen_compat_cohort as batch
from scripts import v2_run_mdgen_external_expansion as ext
from scripts import v2_run_mdgen_length_readout as independent
from scripts import v2_score_atlas_native_extension as benchmark
from scripts.smoke_bioemu2 import checksum
from scripts.v2_benchmark_task_coverage import _write

MODEL="mdgen_250_eigh_chunked"
ARMS=("persistence","target_only","fixed_auxiliary","static_projector",MODEL)


def readouts(stage):
    out=batch.OUT
    cfg=ext.read(out/"config.json")
    cfg_sha=checksum(out/"config.json")
    if any(checksum(Path(p))!=v for p,v in cfg["parents"].items()):
        raise ValueError("registered compatibility comparison sources changed")
    system=batch.SYSTEM
    parent=ext.PARENT
    saved=ext.read(parent/"paired/raw.json")
    saved_scores=ext.read(parent/"paired/summary.json")
    verified=ext.read(parent/"paired/replay.json")
    if saved_scores["raw_sha256"]!=checksum(parent/"paired/raw.json") or verified["summary_sha256"]!=checksum(parent/"paired/summary.json"):
        raise ValueError("prospective PRISM reference scores were not linked to the frozen source replay")
    earlier={(r["origin"],r["family"]):r for r in saved["rows"] if r["system"]==system}
    predictions={(r["origin"],r["family"]):r for r in ext.read(parent/"forecast.json")["rows"] if r["system"]==system}
    protocol,_,_,table,root=comparison.inputs()
    case=next(r for r in ext.read(parent/"config.json")["cases"] if r["system"]==system)
    reg=next(r for r in ext.read(parent/"raw.json")["rows"] if r["system"]==system)
    jobs=cfg["jobs"][:2] if stage=="first" else cfg["jobs"]
    if len(jobs)!=(2 if stage=="first" else 28):
        raise ValueError("incomplete frozen compatibility origin list")
    if stage=="all":
        completed=ext.read(out/"summary.json")
        if (completed["config_sha256"]!=cfg_sha or len(completed["rows"])!=28
                or [ext.read(Path(j["record"])) for j in jobs]!=completed["rows"]):
            raise ValueError("compatibility result registry is incomplete")
    source=comparison.checked_replica(root,case)
    layout=comparison.verified_layout(root,case,table)
    atoms=independent.MatchedAtoms.build(data.atlas_topology(root/case["pdb"]),table)
    if set(layout.source)!=set(atoms.source_index):
        raise ValueError("source and independent Atom14 bindings differ")
    tasks={q:t for q,_,_,t in comparison.queries(case,protocol)}
    nodes={q["task"]["id"]:q["task"]["observable"] for q in case["queries"]}
    nodes["atlas-t11-expanded-dev/0"]={"op":"gyration"}
    records={int(w["origin"]):w["tasks"] for w in reg["t11"]["risk"] if w["tasks"]}
    rows=[]
    for j0,j1 in zip(jobs[::2],jobs[1::2],strict=True):
        origin=j0["origin"]
        if not (j0["draw"]==0 and j1["draw"]==1 and j1["origin"]==origin):
            raise ValueError("paired seeds must have identical physical origin")
        paths=[]
        for j in (j0,j1):
            rec=ext.read(Path(j["record"]))
            p=Path(j["path"])
            if any(rec[k]!=v for k,v in j.items()) or rec["config_sha256"]!=cfg_sha or rec["sha256"]!=checksum(p):
                raise ValueError("archived compatibility seed or output fingerprint mismatch")
            with np.load(p,allow_pickle=False) as a:
                if (a["seed"].item()!=j["seed"] or not np.array_equal(a["time_ns"],np.arange(13)*4/10)
                        or a["full_coordinates_sha256"].item()!=rec["full_coordinates_sha256"]):
                    raise ValueError("wrong compatibility segment, seed or clock")
                paths.append(a["atom14_nm"][1:])
        indices,source_xyz=independent.reference_frames(source,origin,12)
        truth=comparison.verified_layout(root,case,table).from_source(source_xyz)
        registered=[layout.from_atom14(path) for path in paths]
        for family in comparison.GROUPS:
            query=records[origin][family]
            task=tasks[query]
            prior=earlier[origin,family]
            pred=predictions[origin,family]
            measured=operators.execute(task.observable,truth)
            generated=np.stack([operators.execute(task.observable,s) for s in registered])
            check_future=independent.physical_values(family,nodes[query],source_xyz[:,atoms.source_index].astype(float),atoms).astype(float)
            check_paths=np.stack([independent.physical_values(family,nodes[query],atoms.atom14(path),atoms).astype(float) for path in paths])
            diff=np.concatenate([measured-check_future,(generated-check_paths).ravel()])
            error=float(np.abs(np.angle(np.exp(1j*diff)) if family=="T02" else diff).max())
            if (error>(2e-5 if family=="T02" else 1e-10) or prior["truth"]!=measured.tolist()
                    or indices.tolist()!=prior["reference_indices"] or query!=pred["query"] or pred["task_sha256"]!=task.hash
                    or pred["seeds"]!=[j0["seed"],j1["seed"]] or prior["query"]!=query):
                raise ValueError("common physical support, native comparison or frozen PRISM forecast differed")
            scores={arm:comparison.path_scores(family,np.array(z),measured) for arm,z in pred["forecasts"].items()}
            if scores!=prior["scores"]:
                raise ValueError("archived PRISM or persistence score changed")
            scores[MODEL]=comparison.path_scores(family,generated,measured)
            physical_score=independent.direct_score(family,check_paths,check_future)
            discrepancy=max(abs(physical_score[k]-scores[MODEL][k]) for k in physical_score)
            if discrepancy>(3e-5 if family=="T02" else 1e-10):
                raise ValueError("independent physical scores disagree")
            rows.append(dict(system=system,cluster=case["cluster"],origin=origin,family=family,query=query,
                task_sha256=task.hash,reference_indices=indices.tolist(),seeds=pred["seeds"],truth=measured.tolist(),
                forecasts=dict(pred["forecasts"],**{MODEL:generated.tolist()}),mapped_atoms=len(atoms.source_index),
                scores=scores,independent_compat_scores=physical_score,independent_readout_max_delta=error,
                independent_score_max_delta=discrepancy))
    if comparison.coverage._tag(source.path)!=case["xtc_stat"]:
        raise ValueError("ATLAS source changed while reading")
    references=[Path(j["record"]) for j in jobs]
    if stage=="all":
        references.append(out/"summary.json")
    parents={str(p):checksum(p) for p in [out/"config.json",parent/"forecast.json",parent/"paired/raw.json",
              parent/"paired/replay.json",Path(__file__),Path(operators.__file__),Path(independent.__file__),*references]}
    return rows,parents


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("score","verify"))
    parser.add_argument("stage",choices=("first","all"))
    args=parser.parse_args()
    out=batch.OUT/f"readout_{args.stage}"
    tick=time.perf_counter()
    rows,parents=readouts(args.stage)
    assert len(rows)==(3 if args.stage=="first" else 42)
    scores=benchmark.group_means(rows,ARMS)
    if args.action=="score":
        out.mkdir(exist_ok=True)
        _write(out/"raw.json",dict(rows=rows,parents=parents,code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
        _write(out/"summary.json",dict(implementation=MODEL,scores=scores,task_windows=len(rows),proteins=1,origins=len(rows)//3,
                raw_sha256=checksum(out/"raw.json"),elapsed_s=time.perf_counter()-tick,failures=[]))
    else:
        raw,summary=(ext.read(out/n) for n in ("raw.json","summary.json"))
        if rows!=raw["rows"] or parents!=raw["parents"] or scores!=summary["scores"] or checksum(out/"raw.json")!=summary["raw_sha256"]:
            raise ValueError("compatibility evaluation replay differs")
        _write(out/"replay.json",dict(summary_sha256=checksum(out/"summary.json"),task_windows=len(rows),
             exact_score_values=2*len(ARMS)*len(rows),exact_shared_reference_leads=12*len(rows),
             independent_compatibility_score_values=2*len(rows),elapsed_s=time.perf_counter()-tick,failures=[]))


if __name__=="__main__":
    main()
