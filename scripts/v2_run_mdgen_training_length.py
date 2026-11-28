"""Check the native ATLAS training-length segment at the first screened origin of each system."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np

from scripts import v2_run_mdgen_native as original
from scripts.smoke_bioemu2 import checksum, deny_network
from scripts.v2_benchmark_task_coverage import _write

DEFAULT = Path("results/benchmark/mdgen_native_atlas_250f_v1")
FRAMES = 250


def freeze(out):
    parent = original.DEFAULT_DIR
    parents = {str(parent / name): checksum(parent / name) for name in ("config.json", "summary.json", "cli_replay.json")}
    cfg, summary, replay = (json.loads(Path(p).read_bytes()) for p in parents)
    if (summary["config_sha256"] != parents[str(parent/"config.json")] or summary["path_count"] != 56
            or replay["config_sha256"] != summary["config_sha256"] or not all(row["tensor_exact"] for row in replay["rows"])):
        raise ValueError("unverified native source experiment")
    jobs = []
    for row in summary["rows"]:
        if row["index"] == 0:
            stem = Path(row["path"]).stem
            jobs.append(dict(system=row["system"], index=0, origin=row["origin"], seed=row["seed"], draw=row["draw"],
                             parent_draw_sha256=row["sha256"], path=str(out / f"{stem}.npz"),
                             full_path=str(out / f"{stem}.full.npz")))
    if len(jobs) != 4 or len({row["system"] for row in jobs}) != 2:
        raise ValueError("two draws per initial registered origin required")
    _write(out/"config.json", dict(schema="prism-mdgen-atlas-native-training-length-sensitivity-v1", parents=parents,
          code_sha256=checksum(Path(__file__)), code_commit=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
          native_helper_sha256=checksum(Path(original.__file__)), jobs=jobs, source=cfg["native_source"],
          upstream_commit=cfg["upstream_commit"], local_compatibility=cfg["compatibility"],
          checkpoint_sha256=cfg["checkpoint_sha256"], history_frames=1, segment_frames=FRAMES,
          segment_horizon_ns=99.6, score_frames=list(range(1, 13)), native_dt_ns=0.4,
          scored_horizon_ns=4.8, draw_count=2, selection="first frozen origin per screened validation protein",
          stored_frames=list(range(13)), representation="Full native float32 Atom14 positions in nm; exact 13-frame prefix also stored"))


def save_npz(path, **fields):
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / "data.npz"
        np.savez_compressed(temporary, **fields)
        os.link(temporary, path)


def run(out, device):
    config_path = out/"config.json"
    cfg = json.loads(config_path.read_bytes())
    parent = json.loads((original.DEFAULT_DIR/"config.json").read_bytes())
    if (checksum(Path(__file__)) != cfg["code_sha256"] or checksum(Path(original.__file__)) != cfg["native_helper_sha256"]
            or any(checksum(Path(p)) != digest for p, digest in cfg["parents"].items())
            or any(checksum(Path(p)) != digest for p, digest in parent["parents"].items())
            or any(checksum(original.SOURCE/n) != digest for n, digest in parent["deployment_files"].items())
            or checksum(original.WEIGHTS) != parent["checkpoint_sha256"]):
        raise ValueError("upstream evidence or runner changed")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device)
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    os.environ["WANDB_MODE"] = "disabled"
    sys.addaudithook(deny_network)
    sys.path.insert(0, str(original.SOURCE))
    import torch

    cfg_sha = checksum(config_path)
    moment = time.time_ns()
    started = time.perf_counter()
    job = None
    try:
        with tempfile.TemporaryDirectory(prefix="prism-mdgen-250f-") as work, torch.no_grad(), np.load(
                parent["anchor_archive"], allow_pickle=False) as anchors:
            scratch = Path(work)
            native = original.native_functions(dict(parent, num_frames=FRAMES), scratch)
            model = native["NewMDGenWrapper"].load_from_checkpoint(str(original.WEIGHTS)).eval().to("cuda")
            if model.args.num_frames != FRAMES or not model.args.sim_condition or any(getattr(model.args, key) for key in
                    ("tps_condition", "cond_interval", "inpainting", "dynamic_mpnn", "mpnn", "no_frames", "design")):
                raise ValueError("checkpoint training length or conditioning mismatch")
            torch.cuda.synchronize()
            _write(out/f"session_{moment}.json", dict(config_sha256=cfg_sha, init_seconds=time.perf_counter()-started,
                   python=platform.python_version(), cuda_version=torch.version.cuda, torch=str(torch.__version__),
                   gpu=torch.cuda.get_device_name(), gpu_index=device, checkpoint_frames=model.args.num_frames,
                   sampler=model.args.sampling_method, network="blocked", online_logging="disabled"))
            for job in cfg["jobs"]:
                system = job["system"]
                complete = Path(job["full_path"])
                short = Path(job["path"])
                if not complete.exists():
                    start = time.perf_counter()
                    anchor = anchors[system][0:1]
                    np.save(scratch/"anchor.npy", anchor, allow_pickle=False)
                    info = parent["systems"][system]
                    torch.manual_seed(job["seed"])
                    torch.cuda.reset_peak_memory_stats()
                    item = native["get_batch"]("anchor", info["sequence"], model.args.num_frames)
                    batch = next(iter(torch.utils.data.DataLoader([item])))
                    batch = native["tensor_tree_map"](lambda x: x.cuda(), batch)
                    result, _ = native["rollout"](model, batch)
                    xyz = result[0].cpu().numpy() / np.float32(10)
                    mask = np.any(anchor[0] != 0, axis=-1)
                    if (xyz.shape != (FRAMES,len(info["sequence"]),14,3) or xyz.dtype != np.float32
                            or np.any(xyz[:,~mask]) or not np.isfinite(xyz).all()):
                        raise ValueError("inconsistent 250-frame tensor")
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter()-start
                    delta = xyz[0,:,1] - anchor[0,:,1].astype(np.float32)/10
                    save_npz(complete, **{k:job[k] for k in ("system","origin","draw","seed")}, config_sha256=cfg_sha,
                             atom14_nm=xyz, time_ns=np.arange(FRAMES)*4/10, elapsed_seconds=elapsed,
                             peak_allocated_bytes=torch.cuda.max_memory_allocated(), session=moment,
                             anchor_sha256=sha256(anchor.tobytes()).hexdigest(),
                             frame0_ca_rmsd_no_align_nm=float(np.sqrt(np.mean(np.sum(delta**2,axis=-1)))))
                    print(system, job["draw"], elapsed, "seconds", flush=True)
                with np.load(complete, allow_pickle=False) as raw:
                    if any(raw[k].item() != job[k] for k in ("system","origin","draw","seed")) or (
                            raw["config_sha256"].item() != cfg_sha
                            or raw["anchor_sha256"].item() != sha256(anchors[system][0:1].tobytes()).hexdigest()
                            or not np.array_equal(raw["time_ns"], np.arange(FRAMES)*4/10)):
                        raise ValueError("complete trajectory metadata mismatch")
                    if not short.exists():
                        save_npz(short, **{k:raw[k] for k in raw.files if k not in ("atom14_nm","time_ns")},
                                 atom14_nm=raw["atom14_nm"][:13], time_ns=raw["time_ns"][:13], full_sha256=checksum(complete))
        rows = []
        for job in cfg["jobs"]:
            short, complete = Path(job["path"]),Path(job["full_path"])
            full_sha = checksum(complete)
            with np.load(short, allow_pickle=False) as prefix, np.load(complete, allow_pickle=False) as full:
                if (prefix["full_sha256"].item() != full_sha or not np.array_equal(prefix["atom14_nm"], full["atom14_nm"][:13])
                        or not np.array_equal(prefix["time_ns"], parent["nominal_leads_ns"])
                        or any(full[k].item() != prefix[k].item() for k in full.files if k not in ("atom14_nm","time_ns"))):
                    raise ValueError("scoring prefix mismatch")
                rows.append(dict(job,sha256=checksum(short),full_sha256=full_sha, **{k: prefix[k].item() for k in
                    ("elapsed_seconds","peak_allocated_bytes","frame0_ca_rmsd_no_align_nm","session")}))
        _write(out/"summary.json",dict(config_sha256=cfg_sha,rows=rows,path_count=len(rows),
               total_inference_seconds=sum(r["elapsed_seconds"] for r in rows),
               max_peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in rows),
               sessions={p.name:checksum(p) for p in sorted(out.glob("session_*.json"))},
               past_failure_records={p.name:checksum(p) for p in sorted(out.glob("failure_*.json"))}))
    except Exception:
        _write(out/f"failure_{moment}.json",dict(config_sha256=cfg_sha,job=job,elapsed_seconds=time.perf_counter()-started,
                                                traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run"))
    p.add_argument("--out",type=Path,default=DEFAULT)
    p.add_argument("--device",type=int,default=0)
    args=p.parse_args()
    if args.action == "freeze":
        freeze(args.out)
    else:
        run(args.out,args.device)
