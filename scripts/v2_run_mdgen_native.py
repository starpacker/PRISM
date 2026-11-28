"""Run the screened ATLAS anchors through the checkpoint's native MDGen simulation sampler."""
import argparse
import ast
import csv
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

from scripts.smoke_bioemu2 import checksum, deny_network
from scripts.v2_audit_mdgen_atlas_overlap import CHECKPOINT, UPSTREAM
from scripts.v2_benchmark_task_coverage import _write

DEFAULT_DIR = Path("results/benchmark/mdgen_native_atlas_v1")
ANCHOR = Path("results/benchmark/mdgen_atlas_multitask_anchors_v1")
SOURCE = Path("/liuyutian/Aevum/.venv/mdgen/mdgen_source_81482a4")
UPSTREAM_REPO = Path("/liuyutian/Aevum/third_party/mdgen")
WEIGHTS = Path("/liuyutian/mdgen_run/weights/atlas.ckpt")
N_FRAMES = 13
DT_NS = 0.4


def seed_for(system, origin, draw):
    key = f"20261220|{system}|{origin}|{draw}".encode()
    return int.from_bytes(sha256(key).digest()[:4], "little")


def manifest(out, anchor):
    cfg_path, summary_path, array_path = (anchor.with_suffix("." + ext)
                                         for ext in ("config.json", "summary.json", "anchors.npz"))
    cfg, summary = (json.loads(path.read_bytes()) for path in (cfg_path, summary_path))
    parents = {str(path): checksum(path) for path in (cfg_path, summary_path, array_path)}
    if (cfg["upstream_commit"] != UPSTREAM or float(cfg["native_stride_ns"]) != DT_NS
            or cfg["history_frames"] != 1 or summary["config_sha256"] != parents[str(cfg_path)]
            or summary["archive_sha256"] != parents[str(array_path)] or summary["failures"]):
        raise ValueError("bound anchor protocol or native clock differs")
    files = subprocess.check_output(["git", "-C", str(UPSTREAM_REPO), "ls-tree", "-r", "--name-only", UPSTREAM],
                                    text=True).splitlines()
    hashes = {}
    compatibility = {}
    for name in files:
        if name in ("sim_inference.py", "README.md", "splits/atlas_test.csv") or (
                name.startswith("mdgen/") and name.endswith(".py")):
            src = subprocess.check_output(["git", "-C", str(UPSTREAM_REPO), "show", f"{UPSTREAM}:{name}"])
            if name == "mdgen/tensor_utils.py":
                # Existing local PyTorch compatibility fix converts a multidimensional
                # indexing list to a tuple. Verify the entire file against this one edit.
                original = b"    return data[ranges]\n"
                if src.count(original) != 1:
                    raise ValueError("unrecognized native batched_gather implementation")
                compatibility[name] = dict(upstream_sha256=sha256(src).hexdigest(),
                    edit="return data[ranges] becomes return data[tuple(ranges)]", reason="local PyTorch multidimensional indexing")
                src = src.replace(original, b"    return data[tuple(ranges)]\n")
            digest = sha256(src).hexdigest()
            if checksum(SOURCE / name) != digest:
                raise ValueError(f"deployed native source differs from registered commit at {name}")
            hashes[name] = digest
    if checksum(WEIGHTS) != CHECKPOINT:
        raise ValueError("checkpoint differs")
    with (SOURCE / "splits/atlas_test.csv").open() as f:
        seq = {row["name"]: row["seqres"] for row in csv.DictReader(f)}
    systems = {}
    with np.load(array_path, allow_pickle=False) as anchors:
        for row, selected in zip(summary["results"], cfg["selection"], strict=True):
            system, origins = row["system"], row["origins"]
            if (row["retained_history_frames"] != 1 or selected != dict(
                    system=system, replica=row["replica"], origins=origins)
                    or tuple(row["shape"]) != (len(origins), len(seq[system]), 14, 3)
                    or sha256(anchors[system].tobytes()).hexdigest() != row["anchor_sha256"]):
                raise ValueError("per-system origin/sequence shape or anchor hash differs")
            systems[system] = dict(sequence=seq[system], **row)
    jobs = []
    for draw in (0, 1):
        for i in range(max(len(sysinfo["origins"]) for sysinfo in systems.values())):
            for system, info in systems.items():
                if i < len(info["origins"]):
                    origin = info["origins"][i]
                    jobs.append(dict(system=system, origin=origin, index=i, draw=draw, seed=seed_for(system, origin, draw),
                                     path=str(out / f"{system}_{origin:04d}_s{draw}.npz")))
    if len(jobs) != len({j["seed"] for j in jobs}):
        raise ValueError("duplicate per-path seed")
    return dict(schema="prism-mdgen-native-atlas-v1", checkpoint_path=str(WEIGHTS), checkpoint_sha256=CHECKPOINT,
                native_source=str(SOURCE), upstream_commit=UPSTREAM, deployment_files=hashes, compatibility=compatibility, parents=parents,
                anchor_archive=str(array_path), systems=systems, jobs=jobs, num_frames=N_FRAMES,
                native_dt_ns=DT_NS, history_frames=1, num_rollouts_per_call=1, draws_per_origin=2, fit_here=False,
                nominal_leads_ns=[round(i * DT_NS, 1) for i in range(N_FRAMES)],
                evaluation_frames=list(range(1, N_FRAMES)), representation="Atom14 float32 nm in residue_constants order",
                seed_rule="little-endian first 4 bytes of SHA256(20261220|system|origin|draw)",
                generation="Unmodified upstream get_batch, DataLoader batch size 1, rollout, ODE defaults. "
                           "Archive the returned tensor before PDB rounding. Re-seed torch before DataLoader per call.",
                frame_zero="Model reconstructs conditioned index 0. Score only subsequent generated frames.",
                original_cli_reference="ATLAS README uses 250 frames. This native CLI parameter is set to 13 frames.",
                sources="Only one copied anchor frame, its sequence and the frozen model are supplied to inference.",
                code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                code_sha256=checksum(Path(__file__)))


def native_functions(cfg, scratch):
    # sim_inference.py calls main() at import time. Only omit this outer dispatch so one
    # model can serve explicitly seeded independent calls. Do not alter any function.
    entry = SOURCE / "sim_inference.py"
    if checksum(entry) != cfg["deployment_files"][entry.name]:
        raise ValueError("native inference entry changed")
    code = ast.parse(entry.read_bytes(), str(entry))
    last = code.body.pop()
    if ast.dump(last) != ast.dump(ast.parse("main()").body[0]):
        raise ValueError("unrecognized upstream simulation dispatch")
    namespace = {"__file__": str(entry), "__name__": "prism_pinned_mdgen_simulation"}
    argv = sys.argv
    sys.argv = [str(entry), "--sim_ckpt", str(WEIGHTS), "--data_dir", str(scratch), "--num_frames",
                str(cfg["num_frames"]), "--num_rollouts", "1", "--out_dir", str(scratch)]
    try:
        exec(compile(code, str(entry), "exec"), namespace)
    finally:
        sys.argv = argv
    return namespace


def run(out, selected, device):
    cfg_path = out / "config.json"
    cfg = json.loads(cfg_path.read_bytes())
    if (cfg["code_sha256"] != checksum(Path(__file__)) or cfg["checkpoint_sha256"] != checksum(WEIGHTS)
            or any(checksum(SOURCE / n) != v for n, v in cfg["deployment_files"].items())
            or any(checksum(Path(n)) != v for n, v in cfg["parents"].items())):
        raise ValueError("frozen code, local model, native modules or inputs changed")
    jobs = [job for job in cfg["jobs"] if selected(job) and not Path(job["path"]).exists()]
    if not jobs:
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device)
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    os.environ["WANDB_MODE"] = "disabled"
    sys.addaudithook(deny_network)
    sys.path.insert(0, str(SOURCE))
    import torch

    started = time.perf_counter()
    token = time.time_ns()
    cfg_sha = checksum(cfg_path)
    job = None
    try:
        with tempfile.TemporaryDirectory(prefix="prism-native-mdgen-") as tmp, torch.no_grad(), np.load(
                cfg["anchor_archive"], allow_pickle=False) as anchors:
            scratch = Path(tmp)
            native = native_functions(cfg, scratch)
            model = native["NewMDGenWrapper"].load_from_checkpoint(str(WEIGHTS))
            model.eval().to("cuda")
            if not model.args.sim_condition or any(getattr(model.args, k) for k in
                    ("tps_condition", "cond_interval", "inpainting", "dynamic_mpnn", "mpnn", "no_frames", "design")):
                raise ValueError("checkpoint is not the registered first-frame-only simulation model")
            torch.cuda.synchronize()
            _write(out / f"session_{token}.json", dict(config_sha256=cfg_sha, gpu=torch.cuda.get_device_name(),
                device_index=device, python=platform.python_version(), torch=str(torch.__version__), cuda_version=torch.version.cuda,
                peak_load_bytes=torch.cuda.max_memory_allocated(), init_seconds=time.perf_counter()-started,
                requested_paths=len(jobs), network="blocked", online_logging="disabled",
                checkpoint_training_frames=model.args.num_frames, sampler=model.args.sampling_method))
            for job in jobs:
                system, origin, draw = (job[k] for k in ("system", "origin", "draw"))
                info = cfg["systems"][system]
                start = time.perf_counter()
                anchor = anchors[system][job["index"]:job["index"] + 1]
                np.save(scratch / "anchor.npy", anchor, allow_pickle=False)
                torch.manual_seed(job["seed"])
                torch.cuda.reset_peak_memory_stats()
                item = native["get_batch"]("anchor", info["sequence"], model.args.num_frames)
                batch = next(iter(torch.utils.data.DataLoader([item])))
                batch = native["tensor_tree_map"](lambda x: x.cuda(), batch)
                atom14, _ = native["rollout"](model, batch)
                xyz = atom14[0].cpu().numpy() / np.float32(10)
                if (xyz.shape != (N_FRAMES, len(info["sequence"]), 14, 3) or xyz.dtype != np.float32
                        or not np.isfinite(xyz).all()):
                    raise ValueError("native tensor has invalid shape, precision or coordinates")
                delta = xyz[0, :, 1] - anchor[0, :, 1].astype(np.float32) / 10
                ca_reconstruction = float(np.sqrt(np.mean(np.sum(delta**2, axis=-1))))
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                target = Path(job["path"])
                with tempfile.TemporaryDirectory(dir=out) as work:
                    file = Path(work) / "trajectory.npz"
                    np.savez_compressed(file, atom14_nm=xyz, time_ns=cfg["nominal_leads_ns"], seed=job["seed"],
                                        system=system, origin=origin, draw=draw, config_sha256=cfg_sha,
                                        anchor_sha256=sha256(anchor.tobytes()).hexdigest(), session=token,
                                        elapsed_seconds=elapsed, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                        frame0_ca_rmsd_no_align_nm=ca_reconstruction)
                    os.link(file, target)
                print(f"{system} origin {origin} draw {draw}: {elapsed:.2f}s, frame0 CA RMSD {ca_reconstruction:.6f} nm", flush=True)
    except Exception:
        _write(out / f"failure_{token}.json", dict(config_sha256=cfg_sha, job=job,
            elapsed_seconds=time.perf_counter()-started, traceback=traceback.format_exc()))
        raise


def inspect(out, stage):
    cfg_path = out / "config.json"
    cfg = json.loads(cfg_path.read_bytes())
    cfg_sha = checksum(cfg_path)
    rows = []
    subset = {"pilot": lambda j: j["draw"] == j["index"] == 0, "draw0": lambda j: j["draw"] == 0,
              "all": lambda j: True}[stage]
    sessions = {}
    with np.load(cfg["anchor_archive"], allow_pickle=False) as anchors:
        for job in cfg["jobs"]:
            if not subset(job):
                continue
            path = Path(job["path"])
            info = cfg["systems"][job["system"]]
            anchor = anchors[job["system"]][job["index"]:job["index"]+1]
            with np.load(path, allow_pickle=False) as arr:
                if any(arr[k].item() != job[k] for k in ("system", "origin", "seed", "draw")) or (
                        arr["config_sha256"].item() != cfg_sha
                        or arr["anchor_sha256"].item() != sha256(anchor.tobytes()).hexdigest()
                        or not np.array_equal(arr["time_ns"], cfg["nominal_leads_ns"])):
                    raise ValueError(f"trajectory provenance mismatch: {path}")
                xyz = arr["atom14_nm"]
                mask = np.any(anchor[0] != 0, axis=-1)
                if (xyz.dtype != np.float32 or xyz.shape != (N_FRAMES, len(info["sequence"]), 14, 3)
                        or int(mask.sum()) != info["mapped_heavy_atoms"] or np.any(xyz[:,~mask])
                        or not np.isfinite(xyz).all()):
                    raise ValueError(f"output geometry mismatch: {path}")
                sess = f"session_{arr['session'].item()}.json"
                sessions[sess] = checksum(out / sess)
                rows.append(dict(job, sha256=checksum(path), session=sess, **{k: arr[k].item() for k in
                    ("elapsed_seconds", "peak_allocated_bytes", "frame0_ca_rmsd_no_align_nm")}))
    failures = {p.name: checksum(p) for p in sorted(out.glob("failure_*.json"))}
    name = "summary.json" if stage == "all" else f"{stage}.json"
    _write(out / name, dict(config_sha256=cfg_sha, stage=stage, rows=rows, path_count=len(rows), sessions=sessions,
                            past_failure_records=failures, total_inference_seconds=sum(r["elapsed_seconds"] for r in rows),
                            max_peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in rows)))
    print(out / name, len(rows), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "run", "inspect"))
    p.add_argument("--out", type=Path, default=DEFAULT_DIR)
    p.add_argument("--anchor", type=Path, default=ANCHOR)
    p.add_argument("--stage", choices=("pilot", "draw0", "all"), default="all")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--system")
    args = p.parse_args()
    if args.action == "freeze":
        _write(args.out / "config.json", manifest(args.out, args.anchor))
    elif args.action == "inspect":
        inspect(args.out, args.stage)
    else:
        run(args.out, lambda j: (args.system is None or args.system == j["system"]) and (
            args.stage == "all" or (j["draw"] == 0 and (args.stage == "draw0" or j["index"] == 0))), args.device)


if __name__ == "__main__":
    main()
