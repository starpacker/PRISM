"""Measure how much gyration readout error comes from lost within-bead mass moments."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tomllib

import numpy as np

from prism.data import atom_metadata, read_sample
from prism.geometry import radius_of_gyration, residue_centers
from prism.gyration import gyration_decomposition
from prism.projector import MappingSpec
from scripts.audit_data import dump, static_xyz
from scripts.run_latent_pilot import to_replica


def main():
    src = Path("data/manifests/smoke.jsonl")
    cfg = tomllib.loads(Path("configs/q2_diagnostic.toml").read_text())
    stride = tomllib.loads(Path("configs/local.toml").read_text())["smoke"]["atlas_stride"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    rows = []
    for row in map(json.loads, src.read_text().splitlines()):
        if row["dataset"] != "ATLAS" or row["replicate"] != 3:
            continue
        r = to_replica(row)
        mass, units, _ = atom_metadata(r)
        reference = np.asarray(static_xyz(r), dtype=np.float64)
        ref_centers = residue_centers(reference, mass, units)
        max_h = max(cfg["histories"])
        steps = max(cfg["horizons_steps"])
        block = max_h + steps
        xyz = read_sample(r, np.arange(cfg["diagnostic_starts"] * block) * stride).xyz_nm.astype(np.float64)
        index = np.arange(cfg["diagnostic_starts"])[:, None] * block + max_h + np.arange(steps)[None]
        xyz = xyz[index]
        target = radius_of_gyration(xyz, mass)
        centers = residue_centers(xyz, mass, units)
        for k in cfg["beads"]:
            mapping = MappingSpec.uniform(np.bincount(units, weights=mass), k)
            _, static = gyration_decomposition(reference, mass, units, mapping, ref_centers)
            b, internal = gyration_decomposition(xyz, mass, units, mapping, centers)
            err = lambda predicted: float(np.mean(abs(target - predicted)))
            rows.append(dict(
                system=r.system, K=k, mapping_hash=mapping.mapping_hash, replica=3,
                raw_anchor_frames=((np.arange(cfg["diagnostic_starts"]) * block + max_h - 1) * stride).tolist(),
                raw_frames=(index * stride).tolist(), horizon_ns=steps * stride * r.dt_ns,
                center_only_nm=err(np.sqrt(b)), static_moment_nm=err(np.sqrt(b + static)),
                observed_moment_nm=err(np.sqrt(b + internal)),
                observed_moment_scalars_per_frame=1, internal_moment_std_nm2=float(internal.std()),
            ))
        print(r.system, flush=True)
    dump(Path("results/Q1_gyration_readout_diagnosis.json"),
         dict(git_commit=commit, manifest_sha256=sha256(src.read_bytes()).hexdigest(),
              protocol="Readout only on previously examined R3 snapshots", rows=rows))


if __name__ == "__main__":
    main()
