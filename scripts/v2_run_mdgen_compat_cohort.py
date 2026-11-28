"""Resume the separate, full-chain MDGen batch after independently verified eigensolver chunking."""
import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np

from scripts import v2_run_mdgen_eigh_compat as compat
from scripts import v2_run_mdgen_external_expansion as ext
from scripts import v2_run_mdgen_native as native
from scripts.smoke_bioemu2 import checksum, deny_network
from scripts.v2_benchmark_task_coverage import _write
from scripts.v2_run_mdgen_training_length import save_npz

OUT=Path("results/benchmark/mdgen_eigh_compat_6oz1_cohort_v1")
SYSTEM="6oz1_A"


def git(*args):
    for attempt in range(20):
        call=subprocess.run(["git",*args],capture_output=True,text=True)
        if call.returncode==0:
            return call
        if "index.lock" not in call.stderr:
            raise RuntimeError(call.stderr)
        time.sleep(.5+attempt*.1)
    raise RuntimeError("git index lock remains busy")


def checkpoint(paths, message):
    relative=[str(p) for p in paths]
    git("add","-f","--",*relative)
    changes=subprocess.run(["git","diff","--quiet","HEAD","--",*relative])
    if changes.returncode==1:
        git("commit","--only","-m",message,"--",*relative)
    elif changes.returncode:
        raise RuntimeError("cannot inspect native artifact checkpoint")


def freeze():
    inputs=[ext.OUT/"config.json",ext.OUT/"summary.json",ext.PARENT/"anchors.npz",ext.PARENT/"forecast.json",
            ext.PARENT/"paired/raw.json",ext.PARENT/"paired/summary.json",ext.PARENT/"paired/replay.json",
            compat.OUT/"config.json",compat.OUT/"control.json",compat.OUT/"long.json"]
    parents={str(p):checksum(p) for p in inputs}
    base=ext.read(ext.OUT/"config.json")
    completed=ext.read(compat.OUT/"long.json")
    gate=ext.read(compat.OUT/"control.json")
    ref=completed["job"]
    if (not gate["exact_full"] or gate["max_abs_nm"]!=0 or completed["control_sha256"]!=parents[str(compat.OUT/"control.json")]
            or completed["full_shape"]!=[250,643,14,3] or checksum(Path(completed["path"]))!=completed["sha256"]):
        raise ValueError("previous full-chain probe or native full-path equivalence is not verified")
    jobs=[]
    for row in sorted((r for r in base["jobs"] if r["system"]==SYSTEM),key=lambda r:(r["index"],r["draw"])):
        stem=Path(row["path"]).stem
        reused=all(ref[k]==row[k] for k in ("system","index","origin","draw","seed"))
        jobs.append(dict(**{k:row[k] for k in ("system","index","origin","draw","seed")}, reused=reused,
                         path=completed["path"] if reused else str(OUT/f"{stem}.npz"),
                         record=str(OUT/"records"/f"{stem}.json")))
    if len(jobs)!=28 or len({j["seed"] for j in jobs})!=28 or sum(j["reused"] for j in jobs)!=1 or not jobs[0]["reused"]:
        raise ValueError("need two fixed seeds at each frozen long-chain origin")
    if any(j["seed"]!=native.seed_for(SYSTEM,j["origin"],j["draw"]) for j in jobs):
        raise ValueError("frozen seed mismatch")
    _write(OUT/"config.json",dict(schema="prism-mdgen-full-chain-eigh-compat-cohort-v1",
           parents=parents,jobs=jobs,system=SYSTEM,implementation="Separate compatibility implementation; 8192 independent "
           "float32 4x4 CUDA eigh matrices per chunk inside upstream rot_to_quat. Original 643 residues, 250 frames and weights.",
           code_sha256=checksum(Path(__file__)),helper_sha256={str(Path(m.__file__)):checksum(Path(m.__file__)) for m in (native,compat)},
           code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),decode_output="store unrounded "
           "first 13 frames in nm and the SHA256 of all 250 float32 nm frames in C order",source_clock_ns=.1,forecast_dt_ns=.4,
           score_leads=list(range(1,13)),score="Frozen same-Atom14 circular chord energy or nm CRPS at 12 leads, 2 draws "
           "and draw0 diagnostic; compare all archived PRISM arms and exact anchor persistence for this protein.",
           source_weights_sha256=native.CHECKPOINT,upstream=native.UPSTREAM,device=0,history_frames=1,
           observation="Only signed one-frame Atom14 and sequence passed to simulation",fit_here=False))
    (OUT/"records").mkdir(exist_ok=True)


def receipt(j,cfg_sha,anchor_sha):
    path=Path(j["path"])
    if j["reused"]:
        old=ext.read(compat.OUT/"long.json")
        if checksum(path)!=old["sha256"]:
            raise ValueError("bound pilot changed")
        fields=dict(old["corrected"],session="prior_first_draw",generation_config_sha256=old["config_sha256"],
                    chunk_invocations=old["chunk_invocations"])
    else:
        with np.load(path,allow_pickle=False) as a:
            if (a["anchor_sha256"].item()!=anchor_sha or a["config_sha256"].item()!=cfg_sha
                    or any(a[k].item()!=j[k] for k in ("system","origin","draw","seed"))
                    or tuple(a["full_shape"])!=(250,643,14,3)):
                raise ValueError("saved compatibility path provenance mismatch")
            fields={k:a[k].item() for k in ("elapsed_seconds","peak_allocated_bytes","peak_reserved_bytes",
                        "full_coordinates_sha256","session","generation_config_sha256")}
            fields["chunk_invocations"]=json.loads(a["chunk_invocations"].item())
    with np.load(path,allow_pickle=False) as a:
        if (not np.array_equal(a["time_ns"],np.arange(13)*4/10) or a["atom14_nm"].shape!=(13,643,14,3)
                or a["atom14_nm"].dtype!=np.float32 or not np.isfinite(a["atom14_nm"]).all()
                or a["full_coordinates_sha256"].item()!=fields["full_coordinates_sha256"]
                or a["seed"].item()!=j["seed"]):
            raise ValueError("invalid physical prefix or full tensor digest")
    return dict(j,**fields,config_sha256=cfg_sha,anchor_sha256=anchor_sha,sha256=checksum(path))


def run():
    cfg=ext.read(OUT/"config.json")
    sha=checksum(OUT/"config.json")
    if (checksum(Path(__file__))!=cfg["code_sha256"] or any(checksum(Path(p))!=v for p,v in cfg["helper_sha256"].items())
            or any(checksum(Path(p))!=v for p,v in cfg["parents"].items())):
        raise ValueError("frozen native cohort dependency changed")
    old=ext.read(native.DEFAULT_DIR/"config.json")
    if checksum(native.WEIGHTS)!=cfg["source_weights_sha256"] or any(checksum(native.SOURCE/n)!=h for n,h in old["deployment_files"].items()):
        raise ValueError("native checkpoint or modules changed")
    # Kernel-managed exclusivity also releases the lock on process death.
    lock_dir=Path("runs/mdgen_eigh_compat_6oz1_cohort_v1")
    lock_dir.mkdir(exist_ok=True,parents=True)
    with (lock_dir/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/"summary.json").exists():
            return
        os.environ.update(CUDA_VISIBLE_DEVICES="0",TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",WANDB_MODE="disabled")
        sys.addaudithook(deny_network)
        sys.path.insert(0,str(native.SOURCE))
        import torch

        token=time.time_ns()
        start=time.perf_counter()
        job=None
        try:
            with tempfile.TemporaryDirectory(prefix="prism-mdgen-compat-cohort-") as work,torch.no_grad(),np.load(
                    ext.PARENT/"anchors.npz",allow_pickle=False) as anchors:
                packed=anchors[SYSTEM]
                info=ext.read(ext.OUT/"config.json")["systems"][SYSTEM]
                if sha256(packed.tobytes()).hexdigest()!=info["anchor_sha256"]:
                    raise ValueError("changed physical anchor bundle")
                scratch=Path(work)
                entry=native.native_functions(dict(old,num_frames=250),scratch)
                model=entry["NewMDGenWrapper"].load_from_checkpoint(str(native.WEIGHTS)).eval().to("cuda")
                if model.args.num_frames!=250 or not model.args.sim_condition:
                    raise ValueError("incorrect simulation model")
                torch.cuda.synchronize()
                session=OUT/f"session_{token}.json"
                _write(session,dict(config_sha256=sha,pid=os.getpid(),token=token,gpu=torch.cuda.get_device_name(),
                    device=0,torch=str(torch.__version__),cuda_version=torch.version.cuda,network="blocked",
                    online_logging="disabled",init_seconds=time.perf_counter()-start,starting_free_bytes=torch.cuda.mem_get_info()[0]))
                checkpoint([session],"Bind active process and native environment for long-chain compatibility rollouts")
                rows=[]
                for job in cfg["jobs"]:
                    path=Path(job["path"])
                    rec_path=Path(job["record"])
                    anchor=packed[job["index"]:job["index"]+1]
                    anchor_sha=sha256(anchor.tobytes()).hexdigest()
                    if info["origins"][job["index"]]!=job["origin"]:
                        raise ValueError("anchor index and origin mismatch")
                    if not path.exists():
                        if job["reused"] or rec_path.exists():
                            raise ValueError("indexed trajectory is missing")
                        with compat.chunked(torch) as counts:
                            xyz,metrics=compat.generate(torch,entry,model,anchor,info["sequence"],job["seed"],scratch)
                        if counts[250*643]!=1 or xyz.shape!=(250,643,14,3):
                            raise ValueError("registered full-chain generation was not executed")
                        save_npz(path,atom14_nm=xyz[:13],time_ns=np.arange(13)*4/10,**metrics,
                             **{k:job[k] for k in ("system","origin","draw","seed")},full_shape=xyz.shape,
                             chunk_invocations=json.dumps(dict(counts)),session=token,config_sha256=sha,
                             generation_config_sha256=sha,anchor_sha256=anchor_sha)
                        del xyz
                    record=receipt(job,sha,anchor_sha)
                    if not rec_path.exists():
                        _write(rec_path,record)
                    elif ext.read(rec_path)!=record:
                        raise ValueError("saved path and receipt differ")
                    checkpoint([rec_path] if job["reused"] else [rec_path,path],
                               f"Checkpoint compatible full-chain MDGen origin {job['origin']} draw {job['draw']}")
                    rows.append(record)
                    print(f"{len(rows)}/28 origin={job['origin']} draw={job['draw']} seconds={record['elapsed_seconds']:.3f}",flush=True)
            summary=OUT/"summary.json"
            _write(summary,dict(config_sha256=sha,rows=rows,path_count=len(rows),new_draws=sum(not j["reused"] for j in rows),
                    total_inference_seconds=sum(r["elapsed_seconds"] for r in rows),
                    incremental_inference_seconds=sum(r["elapsed_seconds"] for r in rows if not r["reused"]),
                    peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in rows),peak_reserved_bytes=max(r["peak_reserved_bytes"] for r in rows),
                    sessions={p.name:checksum(p) for p in OUT.glob("session_*.json")},
                    failures={p.name:checksum(p) for p in OUT.glob("failure_*.json")}))
            checkpoint([summary],"Complete the separately labeled full-chain MDGen compatibility cohort")
        except Exception:
            failure=OUT/f"failure_{token}.json"
            _write(failure,dict(config_sha256=sha,pid=os.getpid(),job=job,elapsed_seconds=time.perf_counter()-start,
                               traceback=traceback.format_exc()))
            checkpoint([failure],"Keep failed full-chain compatibility attempt and its native origin")
            raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","run"))
    if p.parse_args().stage=="freeze":
        freeze()
    else:
        run()
