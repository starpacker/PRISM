"""Can legal residue-centroid projections retain a local rotamer gate?"""
from collections import Counter
import csv
from pathlib import Path
import subprocess
import tomllib

import mdtraj
import numpy as np

from prism.gating import sustained_visits
from prism.geometry import residue_centers
from prism.projector import MappingSpec
from scripts.audit_data import dump
from scripts.audit_gating_tasks import digest


def states(angles, cfg):
    labels = np.full(len(angles), "I")
    for label, field in (("A", "cypa_open_core_deg"), ("B", "cypa_inward_core_deg")):
        lo, hi = cfg[field]
        labels[(angles >= lo) & (angles <= hi)] = label
    return labels


def geometry(row, root, cfg):
    folder = root / row["run_path"]
    top = mdtraj.load_pdb(str(folder / "topology.pdb")).topology
    heavy = [a.index for a in top.atoms if a.residue.is_protein and a.element is not None and a.element.symbol != "H"]
    traj = mdtraj.load_xtc(str(folder / "trajectory.xtc"), top=top, atom_indices=heavy)
    residue, = [r for r in traj.topology.residues if r.resSeq == cfg["cypa_resseq"] and r.name == "PHE"]
    atoms = {a.name:a.index for a in residue.atoms}
    phi = np.rad2deg(mdtraj.compute_dihedrals(traj, [[atoms[k] for k in ("N", "CA", "CB", "CG")]])[:, 0])
    masses = np.array([a.element.mass for a in traj.topology.atoms])
    units = np.array([a.residue.index for a in traj.topology.atoms])
    centers = residue_centers(traj.xyz.astype(float), masses, units)
    residue_mass = np.bincount(units, weights=masses)
    ts = np.load(folder / "times_ns.npy", allow_pickle=False)
    mask = ts <= cfg["cypa_audit_horizon_ns"] + 1e-8
    features = {}
    for k in (8, 16):
        a, b = np.triu_indices(k, k=1)
        for name, mapping in (("uniform", MappingSpec.uniform(residue_mass, k)),
                               ("one_gate_centroid", MappingSpec.with_singletons(residue_mass, k, [residue.index]))):
            z = mapping.apply(centers[mask])
            features[k, name] = np.linalg.norm(z[:, a] - z[:,b], axis=-1)
    return dict(start=row["start_id"], branch=row["branch_id"], angles=phi[mask], times=ts[mask], features=features)


def fit(train, feature):
    x = np.concatenate([r["features"][feature] for r in train])
    angles = np.deg2rad(np.concatenate([r["angles"] for r in train]))
    y = np.column_stack((np.cos(angles), np.sin(angles)))
    x_mean = x.mean(axis=0)
    x_scale = np.maximum(x.std(axis=0), 1e-5)
    y_mean = y.mean(axis=0)
    x = (x - x_mean) / x_scale
    w = np.linalg.solve(x.T@x/len(x)+.1*np.eye(x.shape[1]), x.T@(y-y_mean)/len(x))
    return x_mean, x_scale, y_mean, w


def assess(records, cfg):
    results = []
    for start in sorted({r["start"] for r in records}):
        train = [x for x in records if x["start"] != start]
        holdout = [x for x in records if x["start"] == start]
        for feature in records[0]["features"]:
            mu, scale, offset, weights = fit(train, feature)
            for test in holdout:
                c = ((test["features"][feature]-mu)/scale)@weights+offset
                pred = np.rad2deg(np.arctan2(c[:, 1], c[:, 0]))
                truth = states(test["angles"], cfg)
                guessed = states(pred, cfg)
                angle_error = np.abs((pred-test["angles"]+180) % 360 - 180)
                results.append(dict(start=start, branch=test["branch"], K=feature[0], arm=feature[1],
                                    angle_mae_deg=float(angle_error.mean()), frames=Counter(truth),
                                    correct=Counter(truth[truth==guessed]),
                                    reference_hit=truth[0]=="A" and bool(sustained_visits(
                                        truth, test["times"], "B", cfg["cypa_dwell_ns"])),
                                    readout_hit=guessed[0]=="A" and bool(sustained_visits(
                                        guessed, test["times"], "B", cfg["cypa_dwell_ns"]))))
    return results


def main():
    cfg = tomllib.loads(Path("configs/phase3_gating.toml").read_text())
    root = Path(cfg["aevum_root"])
    source = root / cfg["cypa_source"]
    with source.open(newline="") as handle:
        records = [geometry(r, root, cfg) for r in csv.DictReader(handle)
                   if float(r["horizon_ns"]) == cfg["cypa_audit_horizon_ns"]]
    result = assess(records, cfg)
    dump(Path("results/phase3_cypa_projected_readout.json"),
         dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
              source_sha256=digest(source), config=cfg, ridge=.1,
              scope="leave-one-start-out static readout, same-parent pilot, scored on true projections",
              atom_reference="N-CA-CB-CG chi1 exact by construction", rows=result))
    print("Scored", len(result), "mapping/branch combinations.")


if __name__ == "__main__":
    main()
