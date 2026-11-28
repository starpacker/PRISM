"""Run unmodified 250-frame MDGen generation on a prospectively registered external ATLAS cohort."""
import argparse
import csv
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

from scripts import v2_run_mdgen_native as native
from scripts.smoke_bioemu2 import checksum, deny_network
from scripts.v2_benchmark_task_coverage import _write
from scripts.v2_run_mdgen_training_length import save_npz

PARENT = Path("results/benchmark/atlas_external_expansion_v1")
OUT = Path("results/benchmark/mdgen_native_atlas_external_v1")


def read(path):
    return json.loads(path.read_bytes())


def freeze():
    parents={str(PARENT/name):checksum(PARENT/name) for name in
             ("config.json","raw.json","summary.json","anchors.npz","forecast.json")}
    src,raw,meta=(read(PARENT/name) for name in ("config.json","raw.json","summary.json"))
    for name,digest in meta["source_receipts"].items():
        if parents[str(PARENT/name)] != digest:
            raise ValueError("prospective enrollment or anchors changed")
    if raw["config_sha256"]!=parents[str(PARENT/"config.json")] or meta["failures"] or raw["failures"]:
        raise ValueError("unverified source registration")
    old = read(native.DEFAULT_DIR/"config.json")
    if (native.UPSTREAM != old["upstream_commit"] or native.CHECKPOINT != old["checkpoint_sha256"]
            or checksum(native.SOURCE/"splits/atlas_test.csv") != old["deployment_files"]["splits/atlas_test.csv"]):
        raise ValueError("pinned native source identity changed")
    with (native.SOURCE/"splits/atlas_test.csv").open() as f:
        sequences={r["name"]:r["seqres"] for r in csv.DictReader(f)}
    registry={r["system"]:r for r in raw["rows"]}
    systems={}
    jobs=[]
    with np.load(PARENT/"anchors.npz",allow_pickle=False) as anchors:
        for case in src["cases"]:
            system=case["system"]
            dates=registry[system]["common_origins"]
            if not dates:
                continue
            sequence=sequences[system]
            array=anchors[system]
            if (case["track"]!="validation_protein" or case["n_residues"]!=len(sequence)
                    or sha256(sequence.encode()).hexdigest()!=case["seq_hash"] or array.dtype!=np.float16
                    or array.shape!=(len(dates),len(sequence),14,3) or len(dates)!=meta["origins_by_system"][system]):
                raise ValueError("single-frame anchor sequence, shape or source identity differs")
            systems[system]=dict(sequence=sequence,cluster=case["cluster"],replica=case["replica"],origins=dates,
                                 residues=len(sequence),anchor_sha256=sha256(array.tobytes()).hexdigest())
            for draw in (0,1):
                for i,origin in enumerate(dates):
                    jobs.append(dict(system=system,origin=origin,index=i,draw=draw,seed=native.seed_for(system,origin,draw),
                                     path=str(OUT/f"{system}_{origin:04d}_s{draw}.npz")))
    if len(jobs)!=2*meta["packed_origins"] or len(systems)!=meta["coverage"]["scoring_groups"]:
        raise ValueError("incomplete prospective cohort")
    _write(OUT/"config.json",dict(schema="prism-mdgen-external-expanded-250f-v1",parents=parents,
        code_sha256=checksum(Path(__file__)),helper_sha256=checksum(Path(native.__file__)),
        code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        previous_native_config_sha256=checksum(native.DEFAULT_DIR/"config.json"),upstream=native.UPSTREAM,
        checkpoint=native.CHECKPOINT,systems=systems,jobs=jobs,frames=250,native_dt_ns=.4,history_frames=1,
        horizon_ns=99.6,score_leads=list(range(1,13)),score_horizon_ns=4.8,device=0,
        procedures="Full chain, original Dopri5 and model precision. For a reproducible native CUDA memory limit or "
                   "architecture length limit, record the first failed system shape and mark remaining same-shape calls unrun. "
                   "Separate worker per protein releases memory before continuing. Persist all 13-frame scoring prefixes "
                   "and the exact float32 nm full-path byte checksum in C order."))


def run(system,first):
    cfg=read(OUT/"config.json")
    old=read(native.DEFAULT_DIR/"config.json")
    if (cfg["code_sha256"]!=checksum(Path(__file__)) or cfg["helper_sha256"]!=checksum(Path(native.__file__))
            or cfg["previous_native_config_sha256"]!=checksum(native.DEFAULT_DIR/"config.json")
            or cfg["checkpoint"] != checksum(native.WEIGHTS)
            or any(checksum(native.SOURCE/p)!=h for p,h in old["deployment_files"].items())
            or cfg["parents"][str(PARENT/"anchors.npz")]!=checksum(PARENT/"anchors.npz")):
        raise ValueError("pinned runner, native model or physical input changed")
    if (OUT/f"unsupported_{system}.json").exists():
        return
    jobs=[j for j in cfg["jobs"] if j["system"]==system and (not first or j["index"]==j["draw"]==0)
          and not Path(j["path"]).exists()]
    if not jobs:
        return
    os.environ.update(CUDA_VISIBLE_DEVICES="0",TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",WANDB_MODE="disabled")
    sys.addaudithook(deny_network)
    sys.path.insert(0,str(native.SOURCE))
    import torch

    start=time.perf_counter()
    token=time.time_ns()
    current=None
    cfg_sha=checksum(OUT/"config.json")
    info=cfg["systems"][system]
    try:
        with tempfile.TemporaryDirectory(prefix="prism-mdgen-ext-") as tmp, torch.no_grad(), np.load(
                PARENT/"anchors.npz",allow_pickle=False) as anchors:
            scratch=Path(tmp)
            array=anchors[system]
            if sha256(array.tobytes()).hexdigest()!=info["anchor_sha256"]:
                raise ValueError("system anchor checksum mismatch")
            entry=native.native_functions(dict(old,num_frames=250),scratch)
            model=entry["NewMDGenWrapper"].load_from_checkpoint(str(native.WEIGHTS)).eval().to("cuda")
            if model.args.num_frames!=250 or not model.args.sim_condition or any(getattr(model.args,k) for k in
                    ("tps_condition","cond_interval","inpainting","dynamic_mpnn","mpnn","no_frames","design")):
                raise ValueError("wrong native simulation model")
            torch.cuda.synchronize()
            free,total=torch.cuda.mem_get_info()
            _write(OUT/f"session_{token}.json",dict(config_sha256=cfg_sha,system=system,init_seconds=time.perf_counter()-start,
                device_index=0,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda_version=torch.version.cuda,
                available_bytes_before_sampling=free,device_capacity_bytes=total,sampler=model.args.sampling_method,
                checkpoint_crop_residues=model.args.crop,checkpoint_frames=model.args.num_frames,network="blocked",
                logging="disabled",planned_jobs=len(jobs)))
            for current in jobs:
                tick=time.perf_counter()
                i=current["index"]
                a=array[i:i+1]
                np.save(scratch/"anchor.npy",a,allow_pickle=False)
                torch.manual_seed(current["seed"])
                torch.cuda.reset_peak_memory_stats()
                item=entry["get_batch"]("anchor",info["sequence"],250)
                batch=entry["tensor_tree_map"](lambda x:x.cuda(),next(iter(torch.utils.data.DataLoader([item]))))
                coords,_=entry["rollout"](model,batch)
                xyz=coords[0].cpu().numpy()/np.float32(10)
                if (xyz.dtype!=np.float32 or xyz.shape!=(250,len(info["sequence"]),14,3) or not np.isfinite(xyz).all()
                        or np.any(xyz[:,~np.any(a[0]!=0,axis=-1)])):
                    raise ValueError("invalid native full-path coordinates")
                torch.cuda.synchronize()
                elapsed=time.perf_counter()-tick
                delta=xyz[0,:,1]-a[0,:,1].astype(np.float32)/10
                save_npz(Path(current["path"]),**{k:current[k] for k in ("system","origin","draw","seed")},
                         atom14_nm=xyz[:13],time_ns=np.arange(13)*4/10,full_shape=np.array(xyz.shape),
                         full_coordinates_sha256=sha256(xyz.tobytes()).hexdigest(),config_sha256=cfg_sha,session=token,
                         elapsed_seconds=elapsed,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                         peak_reserved_bytes=torch.cuda.max_memory_reserved(),anchor_sha256=sha256(a.tobytes()).hexdigest(),
                         frame0_ca_rmsd_no_align_nm=float(np.sqrt(np.mean(np.sum(delta**2,axis=-1)))))
                print(system,current["origin"],current["draw"],round(elapsed,3),flush=True)
                del coords, xyz, batch, item
    except Exception as exc:
        details=dict(config_sha256=cfg_sha,system=system,job=current,session=token,
             elapsed_seconds=time.perf_counter()-start,traceback=traceback.format_exc())
        if torch.cuda.is_initialized():
            details.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
        _write(OUT/f"failure_{token}.json",details)
        if current is not None and isinstance(exc,torch.OutOfMemoryError):
            _write(OUT/f"unsupported_{system}.json",dict(config_sha256=cfg_sha,system=system,shape=[250,info["residues"],14,3],
                   cause="native_cuda_out_of_memory",job=current,failure_file=f"failure_{token}.json"))
            print(system,"native allocation limit",str(exc),flush=True)
            return
        raise


def summarize():
    cfg=read(OUT/"config.json")
    digest=checksum(OUT/"config.json")
    rows,skipped,failed=[],[],[]
    rejected={name:read(OUT/f"unsupported_{name}.json") for name in cfg["systems"] if (OUT/f"unsupported_{name}.json").exists()}
    with np.load(PARENT/"anchors.npz",allow_pickle=False) as anchors:
        for j in cfg["jobs"]:
            p=Path(j["path"])
            s=j["system"]
            if not p.exists():
                failure=rejected.get(s)
                if failure is None:
                    raise ValueError(f"incomplete: {p}")
                if failure["job"]==j:
                    failed.append(dict(j,reason=failure["cause"],receipt=failure["failure_file"]))
                else:
                    skipped.append(dict(j,reason=failure["cause"],evidence_job=failure["job"]))
                continue
            with np.load(p,allow_pickle=False) as arr:
                anchor=anchors[s][j["index"]:j["index"]+1]
                if (any(arr[k].item()!=j[k] for k in ("system","origin","draw","seed"))
                        or arr["config_sha256"].item()!=digest or arr["anchor_sha256"].item()!=sha256(anchor.tobytes()).hexdigest()
                        or not np.array_equal(arr["time_ns"],np.arange(13)*4/10)
                        or list(arr["full_shape"])!=[250,cfg["systems"][s]["residues"],14,3]
                        or arr["atom14_nm"].shape!=(13,cfg["systems"][s]["residues"],14,3)
                        or not np.isfinite(arr["atom14_nm"]).all()):
                    raise ValueError("invalid archived score prefix")
                rows.append(dict(j,sha256=checksum(p),**{k:arr[k].item() for k in ("session","elapsed_seconds",
                    "peak_allocated_bytes","peak_reserved_bytes","frame0_ca_rmsd_no_align_nm","full_coordinates_sha256")}))
    _write(OUT/"summary.json",dict(config_sha256=digest,requested_paths=len(cfg["jobs"]),path_count=len(rows),
            rows=rows,failed=failed,not_run=skipped,scoring_proteins=sorted({r["system"] for r in rows}),
            total_inference_seconds=sum(r["elapsed_seconds"] for r in rows),
            max_peak_allocated_bytes=max((r["peak_allocated_bytes"] for r in rows),default=0),
            sessions={p.name:checksum(p) for p in OUT.glob("session_*.json")},
            failure_receipts={p.name:checksum(p) for p in OUT.glob("failure_*.json")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run","summarize"))
    p.add_argument("--system")
    p.add_argument("--first",action="store_true")
    args=p.parse_args()
    if args.action=="freeze":
        freeze()
    elif args.action=="run":
        run(args.system,args.first)
    else:
        summarize()
