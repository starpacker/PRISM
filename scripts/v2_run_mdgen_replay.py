"""Replay two frozen single-anchor draws through the complete, unmodified local MDGen CLI."""
import argparse
import csv
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import time

import numpy as np

from scripts.smoke_bioemu2 import checksum, deny_network
from scripts.v2_benchmark_task_coverage import _write
from scripts.v2_run_mdgen_native import DEFAULT_DIR, SOURCE, WEIGHTS


def replay(out, device):
    cfg_path = out / "config.json"
    audit_path = out / "pilot.json"
    cfg, audit = (json.loads(p.read_bytes()) for p in (cfg_path, audit_path))
    if (checksum(cfg_path) != audit["config_sha256"] or cfg["checkpoint_sha256"] != checksum(WEIGHTS)
            or any(checksum(SOURCE / n) != v for n, v in cfg["deployment_files"].items())
            or any(checksum(Path(n)) != v for n, v in cfg["parents"].items())):
        raise ValueError("native CLI replay parent changed")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device)
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    os.environ["WANDB_MODE"] = "disabled"
    sys.addaudithook(deny_network)
    sys.path.insert(0, str(SOURCE))
    import mdtraj
    import torch
    from mdgen.residue_constants import restype_1to3, restype_name_to_atom14_names

    entry = SOURCE / "sim_inference.py"
    writer = SOURCE / "mdgen/utils.py"
    rows = []
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="prism-native-cli-replay-") as tmp, np.load(cfg["anchor_archive"]) as anchors:
        work = Path(tmp)
        split = work / "split.csv"
        by_system = {}
        with split.open("w") as file:
            csvout = csv.writer(file)
            csvout.writerow(["name", "seqres"])
            for row in audit["rows"]:
                s = row["system"]
                info = cfg["systems"][s]
                csvout.writerow([s, info["sequence"]])
                np.save(work / f"{s}.npy", anchors[s][row["index"]:row["index"]+1], allow_pickle=False)
                if checksum(Path(row["path"])) != row["sha256"] or s in by_system:
                    raise ValueError("ambiguous pilot or changed tensor")
                by_system[s] = row
        # Upstream exposes no CLI seed. Set the independent draw's seed immediately
        # before its do() body, after model construction. Capture its call to the
        # actual PDB writer and compare the original unrounded tensor elementwise.
        state = {}
        argv = sys.argv
        sys.argv = [str(entry), "--sim_ckpt", str(WEIGHTS), "--data_dir", str(work), "--split", str(split),
                    "--num_frames", str(cfg["num_frames"]), "--num_rollouts", "1", "--out_dir", str(work)]
        # Enable seed injection only for the entry frame's nested do() calls. Local
        # tracing is disabled in every other function. PDB replay is an independent
        # test of both the native trajectory and the public coordinate serialization.
        def on_entry(frame, event, arg):
            if event == "call" and frame.f_code.co_filename == str(entry) and frame.f_code.co_name == "do":
                system = frame.f_locals["name"]
                torch.manual_seed(by_system[system]["seed"])
                state["system"] = system
            if event == "call" and frame.f_code.co_filename == str(writer) and frame.f_code.co_name == "atom14_to_pdb":
                row = by_system[state["system"]]
                with np.load(row["path"], allow_pickle=False) as archive:
                    observed = frame.f_locals["atom14"] / np.float32(10)
                    stored = archive["atom14_nm"]
                    row["max_tensor_delta_nm"] = float(np.max(np.abs(observed - stored)))
                    row["tensor_exact"] = bool(np.array_equal(observed, stored))
            return None
        before = time.perf_counter()
        try:
            sys.settrace(on_entry)
            runpy.run_path(str(entry), run_name="__main__")
        finally:
            sys.settrace(None)
            sys.argv = argv
        cli_seconds = time.perf_counter() - before
        for system, row in by_system.items():
            pdb = work / f"{system}.pdb"
            traj = mdtraj.load(pdb, standard_names=False)
            sequence = cfg["systems"][system]["sequence"]
            names = [restype_name_to_atom14_names[restype_1to3[aa]] for aa in sequence]
            slots = [(a.residue.index, names[a.residue.index].index(a.name)) for a in traj.top.atoms]
            rid, slot = np.asarray(slots).T
            with np.load(row["path"], allow_pickle=False) as archive:
                xyz = archive["atom14_nm"][:, rid, slot]
            if (traj.n_frames != cfg["num_frames"] or len(slots) != len(set(slots))
                    or len(slots) != cfg["systems"][system]["mapped_heavy_atoms"]):
                raise ValueError("native CLI topology differs from the registered atom14 mapping")
            pdb_delta = float(np.abs(traj.xyz - xyz).max())
            if not row.get("tensor_exact") or pdb_delta > 0.000052:
                raise ValueError(f"complete native CLI disagrees with saved draw for {system}: {row.get('max_tensor_delta_nm')} nm, PDB {pdb_delta} nm")
            rows.append(dict(system=system, origin=row["origin"], draw=row["draw"], seed=row["seed"],
                             archive_sha256=row["sha256"], tensor_exact=row["tensor_exact"],
                             max_tensor_delta_nm=row["max_tensor_delta_nm"], pdb_max_delta_nm=pdb_delta,
                             pdb_sha256=checksum(pdb), atoms=traj.n_atoms, frames=traj.n_frames))
    _write(out / "cli_replay.json", dict(config_sha256=checksum(cfg_path), pilot_sha256=checksum(audit_path),
        code_sha256=checksum(Path(__file__)), device_index=device, elapsed_seconds=time.perf_counter()-started,
        native_cli_seconds=cli_seconds, peak_allocated_bytes=torch.cuda.max_memory_allocated(), rows=rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default=DEFAULT_DIR, type=Path)
    p.add_argument("--device", default=0, type=int)
    args = p.parse_args()
    replay(args.out, args.device)
