"""Compare native geometric gate states with local solvent exposure."""
from collections import Counter
import csv
from pathlib import Path
import subprocess
import tomllib

import mdtraj
import numpy as np

from scripts.audit_data import dump
from scripts.audit_gating_tasks import digest


def main():
    cfg = tomllib.loads(Path("configs/phase3_gating.toml").read_text())
    root = Path(cfg["aevum_root"])
    source = root / cfg["cypa_source"]
    results = []
    with source.open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle)
                if float(r["horizon_ns"]) == cfg["cypa_audit_horizon_ns"]]
    for r in rows:
        folder = root / r["run_path"]
        topology = mdtraj.load_pdb(str(folder / "topology.pdb")).topology
        heavy = [a.index for a in topology.atoms if a.element is not None and a.element.symbol != "H"
                 and a.residue.is_protein]
        traj = mdtraj.load_xtc(str(folder / "trajectory.xtc"), top=topology, atom_indices=heavy,
                               stride=cfg["exposure_stride"])
        residue = [res for res in traj.topology.residues if res.resSeq == cfg["cypa_resseq"] and res.name == "PHE"]
        residue, = residue
        ids = {a.name: a.index for a in residue.atoms}
        coords = [ids[n] for n in ("N", "CA", "CB", "CG")]
        angles = np.rad2deg(mdtraj.compute_dihedrals(traj, [coords])[:, 0])
        side = [i for name, i in ids.items() if name not in {"N", "CA", "C", "O", "OXT"}]
        asa = mdtraj.shrake_rupley(traj, probe_radius=cfg["exposure_probe_nm"],
                                   n_sphere_points=cfg["exposure_sphere_points"], atom_indices=side)
        values = asa[:, side].sum(axis=1)
        labels = np.full(len(angles), "I")
        for s, lim in (("A", cfg["cypa_open_core_deg"]), ("B", cfg["cypa_inward_core_deg"])):
            labels[(angles >= lim[0]) & (angles <= lim[1])] = s
        results.append(dict(start=r["start_id"], branch=r["branch_id"], counts=dict(Counter(labels)),
                            median_nm2={s: float(np.median(values[labels == s]))
                                        for s in ("A", "B") if np.any(labels == s)}))
    dump(Path("results/phase3_gating_exposure.json"),
         dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              source_sha256=digest(source), config=cfg, branches=results))
    print("Exposure", len(results), "branches",
          sum(set(x["median_nm2"]) == {"A", "B"} for x in results), "with both angle states on the exposure grid")


if __name__ == "__main__":
    main()
