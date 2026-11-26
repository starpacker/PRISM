"""Re-score registered, local CypA and AdK geometric gating references."""
from collections import Counter
import csv
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import tomllib

import mdtraj
import numpy as np

from prism.gating import sustained_visits
from scripts.audit_data import dump


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read_artifacts(root, records, cfg):
    summary = []
    for item in records:
        folder = root / item["run_path"]
        pdb = folder / "topology.pdb"
        source = folder / "trajectory.xtc"
        timing = folder / "times_ns.npy"
        topology = mdtraj.load_pdb(str(pdb)).topology
        atoms = [a for a in topology.atoms if a.residue.resSeq == cfg["cypa_resseq"] and a.residue.name == "PHE"]
        names = [next(a.index for a in atoms if a.name == n) for n in ("N", "CA", "CB", "CG")]
        traj = mdtraj.load_xtc(str(source), top=topology, atom_indices=np.sort(names))
        indices = np.searchsorted(np.sort(names), names)
        angle = np.rad2deg(mdtraj.compute_dihedrals(traj, [indices])[:, 0])
        ts = np.load(timing, allow_pickle=False)
        if ts.shape != angle.shape or not np.allclose(np.diff(ts), cfg["cypa_grid_ns"]):
            raise ValueError(f"unexpected reference grid: {folder}")
        defined = np.full(len(ts), "I")
        for s, bounds in (("A", cfg["cypa_open_core_deg"]), ("B", cfg["cypa_inward_core_deg"])):
            defined[(angle >= bounds[0]) & (angle <= bounds[1])] = s
        mask = ts <= cfg["cypa_audit_horizon_ns"] + 1e-8
        passages = sustained_visits(defined[mask], ts[mask], "B", cfg["cypa_dwell_ns"])
        sampling = {}
        for stride in cfg["cypa_sampling_strides"]:
            counts = []
            for offset in range(stride):
                sample = np.flatnonzero(mask)[offset::stride]
                visits = sustained_visits(defined[sample], ts[sample], "B", cfg["cypa_dwell_ns"])
                counts.append(bool(visits) and defined[0] == "A")
            sampling[stride] = counts
        ref_hit = item["status"] == "hit"
        hit = defined[0] == "A" and bool(passages)
        summary.append(dict(branch=item["branch_id"], start=item["start_id"], environment=item["environment_id"],
                            protonation=item["protonation_sha256"], topology_sha256=digest(pdb),
                            trajectory_sha256=digest(source), timestamps_sha256=digest(timing),
                            initial_state=defined[0], hit=hit, upstream_hit=ref_hit, end_ns=float(ts[mask][-1]),
                            first_entry_ns=passages[0]["enter_ns"] if hit else None,
                            frames=Counter(defined[mask]), native_frame_stride_hits=sampling, atom_names=["N", "CA", "CB", "CG"]))
    return summary


def main():
    cfg = tomllib.loads(Path("configs/phase3_gating.toml").read_text())
    root = Path(cfg["aevum_root"])
    cypa = root / cfg["cypa_source"]
    with cypa.open(newline="") as handle:
        csv_records = list(csv.DictReader(handle))
    raw = [x for x in csv_records if float(x["horizon_ns"]) == cfg["cypa_audit_horizon_ns"]]
    rows = read_artifacts(root, raw, cfg)
    adk = root / cfg["adk_source"]
    with adk.open(newline="") as handle:
        records = list(csv.DictReader(handle))
    ts = np.array([float(x["time_ns"]) for x in records])
    opening = sustained_visits([x["ap5_cleft_opening"] for x in records], ts, "B", cfg["adk_dwell_ns"])
    closing = sustained_visits([x["ap5_cleft_closing"] for x in records], ts, "B", cfg["adk_dwell_ns"])
    parent = json.loads((root / cfg["adk_metadata"]).read_text())
    result = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "configuration": cfg,
        "cypa": {"source_sha256": digest(cypa), "event_sha256": digest(root / cfg["cypa_event"]),
                 "branches": rows, "upstream_primary_status": dict(Counter(
                     x["status"] for x in csv_records if float(x["horizon_ns"]) == cfg["cypa_primary_horizon_ns"])),
                 "geometric_scope": "side-chain rotamer gate, not a cavity volume measurement"},
        "adk": {"source_sha256": digest(adk), "native_grid_ns": float(np.median(np.diff(ts))),
                "parent_trajectories": parent["independent_parent_trajectories"], "opening": opening,
                "closing": closing, "elapsed_ns": float(ts[-1]-ts[0]),
                "geometric_scope": "ligand cleft aperture proxy from the existing annotated trace"},
    }
    dump(Path("results/phase3_gating_audit.json"), result)
    print(f"CypA {sum(row['hit'] for row in rows)}/{len(rows)} events, "
          f"{sum(row['hit'] != row['upstream_hit'] for row in rows)} annotation disagreements")
    print(f"AdK opening visits {len(opening)}, closing visits {len(closing)}, "
          f"independent parent trajectories {parent['independent_parent_trajectories']}")


if __name__ == "__main__":
    main()
