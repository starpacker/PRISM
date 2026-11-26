"""Audit local reference availability and candidate event coverage at fixed physical horizons."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
import sys

import mdtraj as md
import numpy as np

from prism.gating import sustained_visits
from scripts.audit_data import dump
from scripts.prepare_phase5_atlas_windows import xtc_metadata

AEVUM = Path("/liuyutian/Aevum")
FOLD = Path("/liuyutian/folddata")
HISTORY = .7
HORIZONS = (4, 8, 12, 16, 20, 32, 50, 100)


def record(path):
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def event_counts(t, states, dwell, origin, horizon):
    start = int(np.searchsorted(t, origin - 1e-8))
    stop = int(np.searchsorted(t, origin + horizon + 1e-8, side="right"))
    complete = t[-1] + 1e-8 >= origin + horizon
    eligible = start < len(t) and states[start] == "A"
    visits = sustained_visits(states[start:stop], t[start:stop], "B", dwell) if eligible else []
    return {"complete": bool(complete), "eligible": bool(eligible), "hit": bool(visits)}


def xtc_branches(pools):
    for pool in pools:
        for path in sorted((AEVUM/"data/reference"/pool).glob("*/trajectory.xtc")):
            n, origin, dt_ps, _ = xtc_metadata(path)
            times = origin + np.arange(n)*dt_ps/1000
            yield path, times


def ubq():
    event_file = AEVUM/"systems/ubq_wt_apo_1ubq_A_v1/events/asp52_gly53_ii_to_i.yaml"
    sys.path.insert(0, str(AEVUM))
    from aevum.io import read_doc
    from evaluations.when.extract import extract_states

    event = read_doc(event_file)
    # Keep fixed prefixes because some source XTC files continue to grow.
    caps = {6401: 70, 6402: 85, 6811: 10, 6812: 12, 6821: 50, 6822: 50}
    rows = []
    for path, t in xtc_branches(("ubq_type_ii_matched_md_pilot_v1", "ubq_nmr_selection_matched_dev_v1")):
        seed = int(path.parent.name.rsplit("seed", 1)[1])
        t = t[t <= t[0] + caps[seed] + 1e-8]
        trajectory = md.load_xtc(str(path), top=str(path.with_name("topology.pdb")))[:len(t)]
        atom_map = [{"author_residue": str(a.residue.resSeq), "atom": a.name, "normalized_index": a.index}
                    for a in trajectory.topology.atoms if a.residue.is_protein]
        labels, _ = extract_states(trajectory, event, atom_map)
        labels = np.asarray(labels)
        rows.append({"trajectory": str(path), "start_id": path.parent.name.split("__")[0],
                     "last_time_ns": float(t[-1]), "frozen_prefix_ns": caps[seed], "native_dt_ns": float(t[1]-t[0]),
                     "local_state_frames": dict(Counter(labels.tolist())),
                     "local_only": {str(h): event_counts(t, labels, event["dwell_ns"], t[0] + HISTORY, h)
                                    for h in HORIZONS}})
    return {"protein_count": 1, "xtc_branches": rows,
            "external_parent_record": record(AEVUM/"results/reference/ubq_uq_1d3z_rep3_full_turn_dev_v2/analysis.json"),
            "development_local_proxy": record(event_file), "remote_coupled_label": "not defined"}


def known_branches():
    sys.path.insert(0, str(AEVUM))
    from aevum.io import read_doc
    from evaluations.when.extract import extract_states

    rows = {}
    sources = {
        "cln025": ("cln025_matched_development_pilot_v1", "cln025_apo_5awl_A_v1",
                   ["hairpin_folding", "hairpin_unfolding"]),
        "pdz2": ("ptp1e_pdz2_matched_candidate_v1", "ptp1e_pdz2_apo_7qcx_A_model1_v1",
                 ["groove_compact_to_open"]),
    }
    for tag, (pool, system, names) in sources.items():
        items = []
        for path, t in xtc_branches((pool,)):
            trajectory = md.load_xtc(str(path), top=str(path.with_name("topology.pdb")))
            atom_map = [{"author_residue": str(a.residue.resSeq), "atom": a.name, "normalized_index": a.index}
                        for a in trajectory.topology.atoms if a.residue.is_protein]
            result = {}
            for name in names:
                event_file = AEVUM/"systems"/system/"events"/f"{name}.yaml"
                event = read_doc(event_file)
                # Aevum definitions may refer to a hashed static structure.
                for measure in event.get("measurements", {}).values():
                    if "reference_pdb" in measure:
                        measure["reference_pdb"] = str(AEVUM/measure["reference_pdb"])
                labels, _ = extract_states(trajectory, event, atom_map)
                result[name] = {"states": dict(Counter(labels)), "definition": record(event_file),
                                **event_counts(t, np.asarray(labels), event["dwell_ns"], HISTORY, 16)}
            items.append({"trajectory": str(path), "last_time_ns": float(t[-1]), "events": result})
        rows[tag] = items
    cypa_path = AEVUM/"results/reference/cypa_V1_V2_verified_v1/branches.csv"
    with cypa_path.open() as handle:
        rows["cypa"] = {"source": record(cypa_path),
                    "matched_prehistory": record(AEVUM/"data/reference/cypa_history_inputs_dev_v1/inputs.json"),
                    "branches": list({
            r["branch_id"]: {"trajectory_root": str(AEVUM/r["run_path"]), "start_id": r["start_id"],
                            "observed_ns": float(r["observed_ns"]), "status_5ns": r["status"]}
            for r in csv.DictReader(handle) if r["horizon_ns"] == "5"
        }.values())}
    return rows


def adk():
    source = AEVUM/"results/reference/adk_anton_equilibrium_dev_v1/coordinates.csv"
    physical = AEVUM/"data/external/reference_inputs/adk_anton_equilibrium_v1"
    with source.open() as handle:
        rows = list(csv.DictReader(handle))
    times = np.array([float(r["time_ns"]) for r in rows])
    native = .24
    h = 4
    result = {}
    for horizon in (4, 8, 16, 32, 64, 100):
        future = int(np.ceil(horizon/native))
        starts = list(range(0, len(rows)-(h+future-1), h+future))
        events = {}
        for column in ("lid_nmp_open_to_closed", "lid_nmp_closed_to_open", "ap5_cleft_opening"):
            states = np.array([r[column] for r in rows])
            blocks = [event_counts(times, states, 2., times[i+h-1], future*native) for i in starts]
            events[column] = {"state_frames": dict(Counter(states.tolist())),
                              "eligible_windows": sum(r["eligible"] for r in blocks),
                              "hits": sum(r["hit"] for r in blocks)}
        result[str(horizon)] = {"actual_forecast_ns": native*future, "future_frames": future,
                                "start_native_frames": starts, "events": events}
    return {"coordinate_labels": record(source), "topology": str(physical/"adk4AKE.psf"),
            "trajectory": str(physical/"1ake_007-nowater-core-dt240ps.dcd"),
            "trajectories": 1, "proteins": 1, "native_dt_ns": native, "elapsed_ns": times[-1],
            "role": "development only, one parent", "history_frames": h, "history_span_ns": (h-1)*native,
            "horizons": result}


def fip35_ca(path):
    result = []
    with path.open() as handle:
        for line in handle:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                result.append([float(line[k:k+8]) for k in (30, 38, 46)])
    if len(result) != 35:
        raise ValueError(f"expected 35 C-alpha atoms: {path}")
    return result


def fip35():
    # Timing is a provisional attribution to the published 200 ps Anton grid.
    # Each sampled window also requires every numbered PDB to exist and parse.
    source = FOLD/"AtomicLevelCharacterization"
    h, future, dt = 4, 80, .2
    rng = np.random.default_rng(26112705)
    result = []
    pairs = (((9, 21), (10, 20), (11, 19), (12, 18)), ((20, 29), (21, 28), (22, 27)))
    for name, index_limit in (("ww_1-protein", 500000), ("ww_2-protein", 500000), ("ww_3-protein", 290009)):
        root = source/name/"complex"
        starts = sorted(int(x)*(h+future) for x in rng.choice(index_limit//(h+future), size=24, replace=False))

        def check(start):
            paths = [root/f"{name}_frame{i}.pdb" for i in range(start, start+h+future)]
            try:
                coordinates = np.array([fip35_ca(p) for p in paths])
            except FileNotFoundError:
                return {"start_filename_index": start, "complete": False}
            profiles = []
            for pair in pairs:
                i, j = np.array(pair).T - 1
                profiles.append((np.linalg.norm(coordinates[:, i]-coordinates[:, j], axis=-1) < 6.5).mean(1))
            a, b = profiles
            common = (a <= .25) & (b <= .34)
            targets = ((a >= .99) & (b <= .34), (b >= .99) & (a <= .25))
            visits = [sustained_visits(np.where(v[h:], "B", "I"), np.arange(1, future+1)*dt, "B", 2)
                      for v in targets]
            eligible = bool(common[h-1])
            return {"start_filename_index": start, "complete": True, "eligible": eligible,
                    "route_1_observed": bool(eligible and visits[0]), "route_2_observed": bool(eligible and visits[1])}

        with ThreadPoolExecutor(max_workers=16) as executor:
            windows = list(executor.map(check, starts))
        result.append({"directory": str(root), "windows": windows})
    return {"timing": "provisional 0.2 ns per consecutive filename index; original archive mapping unverified",
            "protein_count": 1, "history_frames": h, "future_frames": future, "runs": result}


def main():
    fold = FOLD/"FastFolding"
    directory_inventory = [{"directory": p.name, "protein": p.name.rsplit("-", 2)[0],
                            "reference_pdb": str(p/f"{p.name}_ref.pdb"), "frame_directory": str(p/"complex")}
                           for p in sorted(fold.glob("*-protein")) if (p/"complex").is_dir()]
    def check_fastfolding_paths(row):
        folder = Path(row["frame_directory"])
        # This shared filesystem exposes the approximate directory entry count
        # as st_size. It is only a guide to finding probe indices.
        ceiling = folder.stat().st_size
        if ceiling > 1000:
            seeds = np.linspace(0, ceiling-100, 5, dtype=int)[1:]
            row["file_index_checks"] = [
                {"start": int(k), "endpoint_pdbs_present": all(
                    (folder/f"{row['directory']}_frame{i}.pdb").is_file() for i in (k, k+83))}
                for k in seeds]
    with ThreadPoolExecutor(max_workers=24) as workers:
        list(workers.map(check_fastfolding_paths, directory_inventory))
    output = {"fit_labels_ready_for_five_tasks": False, "scope": "local data readiness; no model fitting",
              "fastfolding": directory_inventory, "adk": adk(), "ubiquitin": ubq(),
              "other_reference": known_branches(), "fip35": fip35()}
    dump(Path("data/manifests/phase5_event_references.json"), output)


if __name__ == "__main__":
    main()
