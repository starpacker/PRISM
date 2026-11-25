"""Run the native single-anchor MDGen CLI with a locally verified checkpoint."""
import argparse
import csv
import json
from pathlib import Path
import os
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from scripts.smoke_bioemu2 import checksum, deny_network


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aevum", type=Path, default=Path("/liuyutian/Aevum"))
    parser.add_argument("--out", type=Path, default=Path("results/M0_mdgen.json"))
    args = parser.parse_args()
    sys.addaudithook(deny_network)
    import mdtraj
    import numpy as np
    import torch

    path = Path("/liuyutian/mdgen_run")
    checkpoint = path / "weights/atlas.ckpt"
    expected = "bc90c66e7539f52c9d0514aeddd96c552061150a1eef3b10c120bc3aaff08015"
    if checksum(checkpoint) != expected:
        raise ValueError("local checkpoint does not match the registered SHA-256")
    source = args.aevum / ".venv/mdgen/mdgen_source_81482a4"
    entry = source / "sim_inference.py"
    upstream = args.aevum / "third_party/mdgen"
    upstream_commit = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if upstream_commit != "81482a403b91c5a8437046da1d8d321ba97089cc":
        raise ValueError("MDGen upstream revision differs from the known local deployment")
    name = "1btk_A"
    reference = path / f"data_atlas/{name}_R1.npy"
    with (path / "splits_test.csv").open() as handle:
        sequence = next(row["seqres"] for row in csv.DictReader(handle) if row["name"] == name)
    first = np.load(reference, mmap_mode="r", allow_pickle=False)[:1].copy()
    if first.shape != (1, len(sequence), 14, 3) or not np.isfinite(first).all():
        raise ValueError("first-frame structure/sequence mismatch")
    torch.manual_seed(20261125)
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    sys.path.insert(0, str(source))
    started = time.perf_counter()
    with TemporaryDirectory(prefix="prism-mdgen-") as tmp:
        work = Path(tmp)
        initial = work / f"{name}_R1.npy"
        np.save(initial, first, allow_pickle=False)
        split = work / "split.csv"
        split.write_text(f"name,seqres\n{name},{sequence}\n")
        destination = work / "native"
        sys.argv = [str(entry), "--sim_ckpt", str(checkpoint), "--data_dir", str(work),
                    "--split", str(split), "--suffix", "_R1", "--num_frames", "3",
                    "--num_rollouts", "1", "--out_dir", str(destination)]
        runpy.run_path(str(entry), run_name="__main__")
        elapsed = time.perf_counter() - started
        out = mdtraj.load(destination / f"{name}.pdb")
        if out.n_frames != 3 or out.n_residues != len(sequence) or not np.isfinite(out.xyz).all():
            raise ValueError("native trajectory did not match expected dimensions")
        raw = args.out.with_suffix(".npz")
        np.savez_compressed(raw, initial_atom14_angstrom=first, generated_nm=out.xyz,
                            ca_indices=out.top.select("name CA"), time_ns=[0., .4, .8])
        report = dict(status="generated", scope="native ATLAS local single-anchor smoke", system=name,
                      checkpoint_sha256=expected, upstream_commit=upstream_commit, entry_sha256=checksum(entry),
                      prism_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                      anchor_sha256=checksum(initial), output_sha256=checksum(raw), frames=out.n_frames,
                      atoms=out.n_atoms, elapsed_seconds=elapsed, native_dt_ns=.4, seed=20261125,
                      gpu=torch.cuda.get_device_name(), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      network="denied in Python process", training_overlap="not audited for PRISM")
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
