"""Generate author-length native segments for every signed ATLAS anchor and both matched seeds."""
import argparse
import hashlib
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
from scripts import v2_run_mdgen_training_length as pilot
from scripts.smoke_bioemu2 import checksum, deny_network
from scripts.v2_benchmark_task_coverage import _write

DEFAULT = Path("results/benchmark/mdgen_native_atlas_250f_full_v1")


def keyed(rows):
    out = {(r["system"], r["origin"], r["draw"]): r for r in rows}
    if len(out) != len(rows):
        raise ValueError("repeated native draw identity")
    return out


def freeze(out):
    parents = {str(folder / name): checksum(folder / name) for folder in (native.DEFAULT_DIR, pilot.DEFAULT)
               for name in ("config.json", "summary.json")}
    short = json.loads((native.DEFAULT_DIR / "summary.json").read_bytes())
    four = json.loads((pilot.DEFAULT / "summary.json").read_bytes())
    if (short["config_sha256"] != parents[str(native.DEFAULT_DIR/"config.json")] or
            four["config_sha256"] != parents[str(pilot.DEFAULT/"config.json")]):
        raise ValueError("source config and completed result mismatch")
    previous = keyed(four["rows"])
    jobs = []
    for key, row in keyed(short["rows"]).items():
        stem = Path(row["path"]).stem
        identity = {k: row[k] for k in ("system", "origin", "index", "draw", "seed")}
        if key in previous:
            prior = previous.pop(key)
            if any(prior[k] != v for k,v in identity.items()) or prior["parent_draw_sha256"] != row["sha256"]:
                raise ValueError("author-length pilot does not bind to its signed short draw")
            job = dict(identity, **{k:prior[k] for k in ("path", "full_path", "sha256", "full_sha256")},
                       generation_config_sha256=four["config_sha256"], reused=True)
        else:
            job = dict(identity, path=str(out/f"{stem}.npz"), full_path=str(out/f"{stem}.full.npz"), reused=False)
        jobs.append(dict(job, short_path=row["path"], short_sha256=row["sha256"]))
    if previous or len(jobs) != 56 or sum(j["reused"] for j in jobs) != 4:
        raise ValueError("the full registered cohort is required")
    code = {str(p): checksum(p) for p in (Path(__file__), Path(native.__file__), Path(pilot.__file__))}
    _write(out/"config.json", dict(schema="prism-mdgen-250f-all-screened-origins-v1", parents=parents,
        code_sha256=code, code_commit=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(), jobs=jobs,
        model_revision=native.UPSTREAM, checkpoint_sha256=native.CHECKPOINT, frames=250, full_horizon_ns=99.6,
        observations=1, draw_count=2, dt_ns=.4, source_origin_dt_ns=.1, score_indices=list(range(1,13)),
        score_horizon_ns=4.8, selection="all 28 original frozen origins on both screened proteins, regardless of pilot scores",
        physical_tasks=["registered torsion on the unit circle", "registered residue centroid distance", "mass-weighted gyration"],
        score="two-draw empirical circular chordal energy or scalar CRPS, equal positive leads, equal origin weight within "
              "each protein, equal protein weight; draw0 single-path diagnostic", holds_final_confirmation=True))


def summarize(out):
    cfg_path = out/"config.json"
    cfg = json.loads(cfg_path.read_bytes())
    own_hash = checksum(cfg_path)
    parent = json.loads((native.DEFAULT_DIR/"config.json").read_bytes())
    rows = []
    with np.load(parent["anchor_archive"],allow_pickle=False) as anchors:
        for job in cfg["jobs"]:
            full, short = Path(job["full_path"]), Path(job["path"])
            full_sha, prefix_sha = checksum(full), checksum(short)
            if job["reused"] and (full_sha != job["full_sha256"] or prefix_sha != job["sha256"]):
                raise ValueError("reused checksum mismatch")
            expected_hash = job.get("generation_config_sha256", own_hash)
            system = job["system"]
            info = parent["systems"][system]
            i = job["index"]
            anchor = anchors[system][i:i+1]
            with np.load(full,allow_pickle=False) as f, np.load(short,allow_pickle=False) as p:
                xyz = f["atom14_nm"]
                if (any(f[k].item()!=job[k] or p[k].item()!=job[k] for k in ("system","origin","seed","draw"))
                        or xyz.dtype != np.float32 or xyz.shape != (250,len(info["sequence"]),14,3)
                        or not np.isfinite(xyz).all() or np.any(xyz[:,~np.any(anchor[0]!=0,axis=-1)])
                        or info["origins"][i] != job["origin"] or p["full_sha256"].item() != full_sha
                        or p["config_sha256"].item() != expected_hash or f["config_sha256"].item() != expected_hash
                        or f["anchor_sha256"].item() != hashlib.sha256(anchor.tobytes()).hexdigest()
                        or not np.array_equal(p["atom14_nm"],xyz[:13])
                        or not np.array_equal(f["time_ns"],np.arange(250)*4/10)
                        or not np.array_equal(p["time_ns"],f["time_ns"][:13])):
                    raise ValueError("full trajectory and scoring prefix disagree")
                rows.append(dict(job, sha256=prefix_sha, full_sha256=full_sha,
                         full_coordinates_sha256=hashlib.sha256(xyz.tobytes()).hexdigest(),
                         generation_config_sha256=expected_hash, **{k:f[k].item() for k in
                         ("elapsed_seconds","peak_allocated_bytes","frame0_ca_rmsd_no_align_nm","session")}))
    _write(out/"summary.json",dict(config_sha256=own_hash,rows=rows,path_count=len(rows),new_paths=sum(not r["reused"] for r in rows),
       total_inference_seconds=sum(r["elapsed_seconds"] for r in rows),
       new_inference_seconds=sum(r["elapsed_seconds"] for r in rows if not r["reused"]),
       max_peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in rows),
       sessions={str(p):checksum(p) for folder in (out,pilot.DEFAULT) for p in folder.glob("session_*.json")},
       failures={str(p):checksum(p) for folder in (out,pilot.DEFAULT) for p in folder.glob("failure_*.json")}))


def run(out):
    cfg_path = out/"config.json"
    cfg = json.loads(cfg_path.read_bytes())
    parent = json.loads((native.DEFAULT_DIR/"config.json").read_bytes())
    for files in (cfg["parents"], cfg["code_sha256"], parent["parents"]):
        if any(checksum(Path(n)) != digest for n,digest in files.items()):
            raise ValueError("frozen dependency changed")
    if checksum(native.WEIGHTS) != native.CHECKPOINT or any(checksum(native.SOURCE/n)!=digest for n,digest in parent["deployment_files"].items()):
        raise ValueError("native checkpoint or deployed source changed")
    os.environ.update(CUDA_VISIBLE_DEVICES="0", TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1", WANDB_MODE="disabled")
    sys.addaudithook(deny_network)
    sys.path.insert(0,str(native.SOURCE))
    import torch

    moment = time.time_ns()
    started = time.perf_counter()
    cfg_sha = checksum(cfg_path)
    job = None
    try:
        with tempfile.TemporaryDirectory(prefix="prism-mdgen-full-cohort-") as tmp, torch.no_grad(), np.load(
                parent["anchor_archive"],allow_pickle=False) as anchors:
            scratch = Path(tmp)
            entry = native.native_functions(dict(parent,num_frames=250),scratch)
            model = entry["NewMDGenWrapper"].load_from_checkpoint(str(native.WEIGHTS)).eval().to("cuda")
            if model.args.num_frames != 250 or not model.args.sim_condition or any(getattr(model.args,k) for k in
                    ("tps_condition","cond_interval","inpainting","dynamic_mpnn","mpnn","no_frames","design")):
                raise ValueError("native model checkpoint is not the first-frame ATLAS checkpoint")
            torch.cuda.synchronize()
            _write(out/f"session_{moment}.json",dict(config_sha256=cfg_sha,version=str(torch.__version__),
                 cuda_version=torch.version.cuda,gpu=torch.cuda.get_device_name(),physical_index=0,
                 init_seconds=time.perf_counter()-started,network="blocked",online_logging="disabled",
                 sampler=model.args.sampling_method))
            for job in cfg["jobs"]:
                if job["reused"]:
                    continue
                full,short = Path(job["full_path"]),Path(job["path"])
                if not full.exists():
                    tick=time.perf_counter()
                    system,i=job["system"],job["index"]
                    info=parent["systems"][system]
                    anchor=anchors[system][i:i+1]
                    if info["origins"][i] != job["origin"] or native.seed_for(system,job["origin"],job["draw"])!=job["seed"]:
                        raise ValueError("origin or seed mismatch")
                    np.save(scratch/"anchor.npy",anchor,allow_pickle=False)
                    torch.manual_seed(job["seed"])
                    torch.cuda.reset_peak_memory_stats()
                    item=entry["get_batch"]("anchor",info["sequence"],250)
                    batch=entry["tensor_tree_map"](lambda x:x.cuda(),next(iter(torch.utils.data.DataLoader([item]))))
                    result,_ = entry["rollout"](model,batch)
                    xyz=result[0].cpu().numpy()/np.float32(10)
                    if not np.isfinite(xyz).all() or xyz.shape!=(250,len(info["sequence"]),14,3):
                        raise ValueError("invalid native trajectory")
                    torch.cuda.synchronize()
                    elapsed=time.perf_counter()-tick
                    delta=xyz[0,:,1]-anchor[0,:,1].astype(np.float32)/10
                    pilot.save_npz(full,**{k:job[k] for k in ("system","origin","draw","seed")}, config_sha256=cfg_sha,
                              atom14_nm=xyz,time_ns=np.arange(250)*4/10,session=moment,elapsed_seconds=elapsed,
                              peak_allocated_bytes=torch.cuda.max_memory_allocated(),anchor_sha256=hashlib.sha256(anchor.tobytes()).hexdigest(),
                              frame0_ca_rmsd_no_align_nm=float(np.sqrt(np.mean(np.sum(delta**2,axis=-1)))))
                    print(job["system"],job["origin"],job["draw"],round(elapsed,3),"seconds",flush=True)
                if not short.exists():
                    with np.load(full,allow_pickle=False) as raw:
                        pilot.save_npz(short,**{k:raw[k] for k in raw.files if k not in ("atom14_nm","time_ns")},
                             atom14_nm=raw["atom14_nm"][:13],time_ns=raw["time_ns"][:13],full_sha256=checksum(full))
        summarize(out)
    except Exception:
        _write(out/f"failure_{moment}.json",dict(job=job,elapsed_seconds=time.perf_counter()-started,traceback=traceback.format_exc()))
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run"))
    p.add_argument("--out",type=Path,default=DEFAULT)
    args=p.parse_args()
    if args.action=="freeze":
        freeze(args.out)
    else:
        run(args.out)
