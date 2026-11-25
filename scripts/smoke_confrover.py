"""Replay the local author-example deployment with offline weights and cache."""
import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from scripts.smoke_bioemu2 import checksum, deny_network


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aevum", type=Path, default=Path("/liuyutian/Aevum"))
    parser.add_argument("--out", type=Path, default=Path("results/M0_confrover.json"))
    args = parser.parse_args()
    out = args.out.resolve()
    cwd = Path.cwd()
    sys.addaudithook(deny_network)
    import mdtraj as md
    import numpy as np
    import torch

    repo = args.aevum / "third_party/confrover"
    weights = args.aevum / "weights"
    first = weights / "confrover/base-20m-v1.0/confrover_base_20m_v1_0.pt"
    openfold = weights / "confrover/cache/openfold_params/finetuning_no_templ_ptm_1.pt"
    expected = {
        first: "4ba22c4a83c21fc139b689cfb63ff48bbf451346ff3995d658cf158907f4c4c6",
        openfold: "1a179937a6f61143c41f8b6a0b763ac1f4762c9dc63d2fb151240930c110bee1",
    }
    if any(checksum(path) != digest for path, digest in expected.items()):
        raise ValueError("ConfRover checkpoint or local OpenFold supporting asset mismatch")
    source = args.aevum / "models/confrover/official_example.py"
    version = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    os.environ["AEVUM_WEIGHT_ROOT"] = str(weights)
    torch.manual_seed(20261125)
    with TemporaryDirectory(prefix="prism-confrover-") as tmp:
        destination = Path(tmp)
        before = time.perf_counter()
        try:
            os.chdir(repo)
            sys.argv = [str(source), str(first), str(destination)]
            runpy.run_path(str(source), run_name="__main__")
        finally:
            os.chdir(cwd)
        wall = time.perf_counter() - before
        xtc, = destination.rglob("*.xtc")
        meta = json.loads(xtc.with_suffix(".json").read_text())
        trajectory = md.load_xtc(str(xtc), top=str(xtc.with_suffix(".pdb")))
        if trajectory.n_frames != 2 or not np.isfinite(trajectory.xyz).all():
            raise ValueError("ConfRover returned invalid coordinates")
        dt = .01 * meta["stride_in_10ps"]
        raw = out.with_suffix(".npz")
        np.savez_compressed(raw, xyz_nm=trajectory.xyz, time_ns=np.arange(2) * dt)
        out.write_text(json.dumps(dict(status="generated", scope="native example technical smoke",
             model_commit=version, prism_commit=commit, checkpoint_sha256=expected[first],
             openfold_sha256=expected[openfold], source_sha256=checksum(source),
             output_sha256=checksum(raw), n_frames=trajectory.n_frames, n_atoms=trajectory.n_atoms,
             dt_ns=dt, initial_wrapper_seed=20261125, native_seed=42, wall_seconds=wall, gpu=torch.cuda.get_device_name(),
             torch=str(torch.__version__), network="denied in Python process"), indent=2) + "\n")


if __name__ == "__main__":
    main()
