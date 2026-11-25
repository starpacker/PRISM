"""Inventory a fixed length-stratified subset of both local datasets."""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time
import tomllib

import h5py
import mdtraj as md
import numpy as np

from prism.data import atlas_topology, atom_metadata, inspect_atlas, inspect_mdcath
from prism.data import md_group, md_sequence, read_sample
from prism.geometry import maximum_bond_nm, radius_of_gyration, residue_centers, whole_coordinates
from prism.splits import assign_splits, groups, purged_ranges, stable_rank
from prism.tasks import observe, reference_tasks


def source_catalog(paths):
    atlas = {p.name: p / f"{p.name}.pdb" for p in Path(paths["atlas"]).iterdir() if p.is_dir()}
    mdcath = {p.stem.removeprefix("mdcath_dataset_"): p
              for p in Path(paths["mdcath"]).glob("mdcath_dataset_*.h5")}
    return {"ATLAS": atlas, "mdCATH": mdcath}


def sequence(dataset, path):
    if dataset == "ATLAS":
        return atlas_topology(path).to_fasta()[0]
    with h5py.File(path) as handle:
        return md_sequence(md_group(handle))


def select_systems(catalog, count, seed):
    records = []
    errors = []
    for dataset, systems in catalog.items():
        ordered_ids = sorted(systems, key=lambda name: stable_rank(seed, f"{dataset}:{name}"))
        pool = []
        for name in ordered_ids[:4 * count]:
            try:
                seq = sequence(dataset, systems[name])
                if len(seq) >= 16:
                    pool.append((dataset, name, seq))
            except (OSError, ValueError) as exc:
                errors.append({"system": name, "dataset": dataset, "stage": "topology_screen", "error": str(exc)})
        pool.sort(key=lambda row: (len(row[2]), row[1]))
        if len(pool) < count:
            raise ValueError(f"not enough eligible topologies in {dataset}")
        for i, length_bin in enumerate(np.array_split(np.arange(len(pool)), count)):
            best = min(length_bin, key=lambda index: stable_rank(seed + i, pool[index][1]))
            records.append(pool[best])
    return records, errors


def static_xyz(replica):
    if replica.dataset == "ATLAS":
        return md.load_pdb(str(replica.topology)).xyz[0]
    with h5py.File(replica.path) as handle:
        pdb = md_group(handle)["pdbProteinAtoms"][()].decode()
    rows = [line for line in pdb.splitlines() if line.startswith(("ATOM  ", "HETATM"))]
    return np.array([[float(row[i:i + 8]) / 10 for i in (30, 38, 46)] for row in rows])


def sampled_hash(path):
    # Size plus three 64 KiB blocks. This explicitly identifies a partial fingerprint.
    size = path.stat().st_size
    digest = sha256(str(size).encode())
    with path.open("rb") as handle:
        for offset in sorted({0, size // 2, max(0, size - 65536)}):
            handle.seek(offset)
            digest.update(handle.read(65536))
    return digest.hexdigest()


def dump(path, payload):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def audit_replica(replica, metadata, tasks, settings, group, split, file_hash):
    masses, residue_index, bonds = metadata
    stride = settings["atlas_stride"] if replica.dataset == "ATLAS" else 1
    indices = np.linspace(0, (replica.n_frames - 1) // stride, 17, dtype=int) * stride
    before = time.perf_counter()
    sample = read_sample(replica, indices)
    elapsed = time.perf_counter() - before
    xyz = sample.xyz_nm
    raw_bond = maximum_bond_nm(xyz, bonds)
    if replica.dataset == "mdCATH":
        xyz = whole_coordinates(xyz, sample.box_nm, bonds)
    max_bond = maximum_bond_nm(xyz, bonds)
    if max_bond > .30:
        raise ValueError(f"abnormal covalent bond after PBC handling: {max_bond:.5f} nm")
    rg_disagreement = None
    if replica.dataset == "mdCATH":
        with h5py.File(replica.path) as handle:
            traj = handle[replica.system][str(replica.temperature_k)][str(replica.replicate)]
            rg_disagreement = float(abs(radius_of_gyration(xyz, masses) - traj["gyrationRadius"][indices]).max())
            if replica.force_aligned and not np.isfinite(traj["forces"][indices]).all():
                raise ValueError("nonfinite sampled forces")
    res_xyz = residue_centers(xyz, masses, residue_index)
    labels = {task.name: observe(task, xyz, masses, res_xyz).tolist() for task in tasks}
    horizon = settings["max_horizon_frames"] if replica.dataset == "ATLAS" else 25
    if replica.dataset == "ATLAS":
        within = {1: "fit_inner_select", 2: "fit", 3: "test"}[replica.replicate]
        ranges = purged_ranges((replica.n_frames - 1) // stride + 1, settings["max_history"], horizon) if within == "fit_inner_select" else None
    else:
        within = ("fit", "fit", "fit", "validation", "test")[replica.replicate]
        ranges = None
    row = asdict(replica)
    row.update(path=str(replica.path), topology=str(replica.topology), cluster=group, split=split,
               n_residues=replica.n_residues, within_protein_split=within, fit_select_ranges=ranges,
               duration_ns=round((replica.n_frames - 1) * replica.dt_ns, 10), coordinate_unit="nm",
               seq_hash=sha256(replica.sequence.encode()).hexdigest(), atom_selection="all supplied protein atoms",
               force_available=replica.force_unit is not None, force_unit=replica.force_unit,
               checksum_method="sha256-size-and-three-64KiB-blocks", file_checksum=file_hash,
               topology_checksum=sampled_hash(replica.topology) if replica.path != replica.topology else file_hash,
               sampled_frame_count=len(indices), sample_load_seconds=elapsed, raw_max_bond_nm=raw_bond,
               checked_max_bond_nm=max_bond, rg_disagreement_nm=rg_disagreement,
               pbc_handling="provider-made-whole" if replica.dataset == "ATLAS" else "PSF bond traversal",
               timestamp_source="XTC" if replica.dataset == "ATLAS" else "local release documentation",
               weight_source="element masses" if replica.dataset == "ATLAS" else "PSF")
    return row, {"frame_indices": indices.tolist(), "time_ns": sample.time_ns.tolist(), "values": labels}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/local.toml"))
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text())
    settings = config["smoke"]
    catalog = source_catalog(config["paths"])
    records, errors = select_systems(catalog, settings["per_dataset"], settings["seed"])
    clusters = groups(records, config["groups"]["identity"], config["groups"]["coverage"])
    splits = assign_splits(clusters, settings["seed"])
    sample_design = [dict(dataset=d, system=s, n_residues=len(seq), cluster=clusters[d, s], split=splits[d, s])
                     for d, s, seq in records]
    dump(args.out / "data/splits/smoke.json", sample_design)
    rows, samples = [], {}
    for dataset, name, _ in records:
        print(dataset, name, flush=True)
        labels = samples[f"{dataset}:{name}"] = {}
        path = catalog[dataset][name]
        metadata, tasks = None, None
        for replica_id in (range(1, 4) if dataset == "ATLAS" else range(5)):
            try:
                replica = (inspect_atlas(path, replica_id) if dataset == "ATLAS" else
                           inspect_mdcath(path, settings["mdcath_temperature_k"], replica_id))
                if metadata is None:
                    masses, residue_ids, bonds = atom_metadata(replica)
                    static = residue_centers(static_xyz(replica), masses, residue_ids)
                    tasks = reference_tasks(static, 1 if dataset == "ATLAS" else 5,
                                            settings["contact_threshold_nm"], settings["min_sequence_separation"])
                    metadata = masses, residue_ids, bonds
                    labels["tasks"] = [asdict(task) for task in tasks]
                row, sample = audit_replica(replica, metadata, tasks, settings, clusters[dataset, name],
                                            splits[dataset, name], sampled_hash(replica.path))
                if len(tasks) != 5:
                    row["quality_flags"] = ["some_static_contact_queries_unavailable"]
                else:
                    row["quality_flags"] = []
                rows.append(row)
                labels[str(replica_id)] = sample
            except (OSError, RuntimeError, ValueError, IndexError, KeyError) as exc:
                errors.append({"system": name, "dataset": dataset, "replicate": replica_id,
                               "stage": "trajectory_audit", "error": str(exc)})
                print(errors[-1], file=sys.stderr, flush=True)
    manifest_path = args.out / "data/manifests/smoke.jsonl"
    manifest_path.parent.mkdir(exist_ok=True, parents=True)
    manifest_path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
    dump(args.out / "results/M0_reference_samples.json", samples)
    summary = {
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "config": config,
        "catalog_system_counts": {key: len(val) for key, val in catalog.items()},
        "sampled_replica_counts": dict(Counter(row["dataset"] for row in rows)),
        "sampled_split_counts": dict(Counter(row["split"] for row in sample_design)),
        "manifest_sha256": sha256(manifest_path.read_bytes()).hexdigest(),
        "errors": errors,
    }
    dump(args.out / "results/M0_audit_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
