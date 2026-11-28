"""Freeze and measure T02/T04 task coverage on already exposed ATLAS development data."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
import tomllib

import mdtraj as md
import numpy as np

from prism import data
from prism.v2.labels import in_state, label_future
from prism.v2.operators import Structure, execute
from prism.v2.taskspec import parse_task


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/benchmark"
INPUTS = (
    ROOT / "data/splits/global_canonical.json",
    ROOT / "results/v2/p2/atlas_t01_pilot_config.json",
    ROOT / "results/v2/p2/atlas_t11_expanded_dev_config.json",
)
STRIDE_NS = 0.1
HISTORY_NS = 2.0
HORIZON_NS = 5.0
DWELL_NS = 0.2
CONTACT_NM = 0.8


def window_origins(n_frames, history, horizon):
    if n_frames < 0 or history < 1 or horizon < 1:
        raise ValueError("invalid frame counts")
    return range(history - 1, n_frames - horizon, history + horizon)


def contact_windows(values, starts, task):
    """Use only observed stable state to establish risk, then label the future."""
    values = np.asarray(values)
    prediction = task.prediction
    dwell = task.dwell_frames
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("contact distance series must be finite and one-dimensional")
    if prediction.type != "first_passage" or dwell > task.protocol.history_frames:
        raise ValueError("contact tasks require a first-passage event and an observable dwell")
    opposite = "above" if prediction.direction == "below" else "below"
    windows = []
    for start in starts:
        if not task.protocol.history_frames - 1 <= start < len(values) - task.horizon_frames:
            raise ValueError(f"invalid contact window {start}")
        observed = values[start - dwell + 1:start + 1]
        if not in_state(observed, prediction.threshold, opposite).all():
            continue
        label = label_future(task, values, start)
        windows.append({"start": start, "event_lead": label.event_frame - start if label.event else None})
    return windows


def circular_energy(paths, truth):
    """Time mean of an empirical energy score on the unit-circle embedding."""
    paths = np.asarray(paths, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if (truth.ndim != 1 or not len(truth) or paths.ndim != 2 or not len(paths)
            or paths.shape[1:] != truth.shape
            or not np.isfinite(paths).all() or not np.isfinite(truth).all()):
        raise ValueError("torsion paths and reference must be finite and on the same future grid")
    error = 2 * np.abs(np.sin((paths - truth) / 2)).mean()
    spread = np.abs(np.sin((paths[:, None, :] - paths[None, :, :]) / 2)).mean()
    return float(error - spread)


def _center(residue, name=None):
    selector = {"residues": [residue.index]}
    if name is not None:
        selector["names"] = [name]
    return {"op": "center", "select": selector}


def _task(query_id, observable, prediction):
    return {
        "id": query_id,
        "observable": observable,
        "prediction": {"horizon_ns": HORIZON_NS, **prediction},
        "protocol": {"stride_ns": STRIDE_NS, "observed_history_ns": HISTORY_NS},
        "condition": {"temperature_K": 300},
    }


def build_queries(reference):
    """Instantiate tasks from one static PDB and its topology."""
    top = reference.topology
    coordinates = reference.xyz[0].astype(float)
    bonds = {tuple(sorted((left.index, right.index))) for left, right in top.bonds}
    queries = []
    for kind, calculator, peptide in (("phi", md.compute_phi, (0, 1)), ("psi", md.compute_psi, (2, 3))):
        indices, _ = calculator(reference, periodic=False)
        candidates = []
        for row in indices:
            atoms = [top.atom(int(index)) for index in row]
            left, right = (atoms[i].index for i in peptide)
            if (tuple(sorted((left, right))) in bonds
                    and np.linalg.norm(coordinates[left] - coordinates[right]) <= 0.20
                    and all(sum(a.name == atom.name for a in atom.residue.atoms) == 1 for atom in atoms)):
                candidates.append(atoms)
        for index in sorted({len(candidates) // 3, len(candidates) * 2 // 3}) if candidates else []:
            atoms = candidates[index]
            residue = atoms[2 if kind == "phi" else 1].residue
            query_id = f"T02_{kind}_{residue.index}"
            observable = {"op": "torsion", **{
                key: _center(atom.residue, atom.name) for key, atom in zip("abcd", atoms, strict=True)
            }}
            queries.append(dict(family="T02", kind=kind, residue_indices=[residue.index],
                atom_indices=[atom.index for atom in atoms], metric="circular_energy",
                task=_task(query_id, observable, {"type": "path", "unit": "rad"})))

    residues = [r for r in top.residues if r.is_protein and any(a.name == "CA" for a in r.atoms)]
    centroids = {r.index: coordinates[np.array([a.index for a in r.atoms])].mean(axis=0) for r in residues}
    ranked = []
    for left, right in combinations(residues, 2):
        if left.chain.index != right.chain.index or right.index - left.index < 4:
            continue
        distance = float(np.linalg.norm(centroids[left.index] - centroids[right.index]))
        if abs(distance - CONTACT_NM) <= 0.15:
            ranked.append((abs(distance - CONTACT_NM), left.index, right.index, distance))
    used = set()
    for _, left, right, distance in sorted(ranked):
        if left in used or right in used:
            continue
        used.update((left, right))
        residue_a, residue_b = top.residue(left), top.residue(right)
        observable = {"op": "distance", "a": _center(residue_a), "b": _center(residue_b), "quantize": -1}
        atoms = [a.index for residue in (residue_a, residue_b) for a in residue.atoms]
        for kind, direction in (("formation", "below"), ("break", "above")):
            query_id = f"T04_{kind}_{left}_{right}"
            prediction = {"type": "first_passage", "unit": "nm", "direction": direction,
                          "threshold": CONTACT_NM, "dwell_ns": DWELL_NS}
            queries.append(dict(family="T04", kind=kind, residue_indices=[left, right], atom_indices=atoms,
                reference_distance_nm=distance, metric="event_brier",
                task=_task(query_id, observable, prediction)))
        if len(used) == 8:
            break
    return queries


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _tag(path):
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _write(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as scratch:
        temporary = Path(scratch) / "artifact"
        temporary.write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n")
        os.link(temporary, path)


def freeze_protocol(atlas_root):
    """Writeable configuration derives only from past registries and static PDBs."""
    split, pilot, expanded = (json.loads(path.read_bytes()) for path in INPUTS)
    canonical_hash = _digest(INPUTS[0])
    if any(doc["canonical_split_sha256"] != canonical_hash for doc in (pilot, expanded)):
        raise ValueError("existing cohort split hash does not match the canonical registry")
    canonical = {row["system"]: row for row in split["systems"] if row["dataset"] == "ATLAS"}
    tracks = {
        "train": (pilot["systems"]["train"], 1, "train"),
        "validation_replica": (pilot["systems"]["train"], 2, "train"),
        "validation_protein": ([*pilot["systems"]["validation"], *expanded["cohort"]], 1, "validation"),
    }
    train_clusters = set()
    validation_clusters = set()
    cases, failures = [], []
    for track, (records, replica, split_name) in tracks.items():
        for row in records:
            system = row["system"]
            reg = canonical[system]
            if reg["cluster"] != row["cluster"] or reg["split"] != split_name:
                raise ValueError(f"unexpected canonical assignment: {system}, {track}")
            clusters = validation_clusters if split_name == "validation" else train_clusters
            clusters.add(reg["cluster"])
            pdb = atlas_root / system / f"{system}.pdb"
            xtc = pdb.with_name(f"{system}_prod_R{replica}_fit.xtc")
            try:
                reference = md.load_pdb(str(pdb))
                if reference.n_frames != 1:
                    raise ValueError("static reference PDB must have exactly one frame")
                queries = build_queries(reference)
                if any(not any(q["family"] == family for q in queries) for family in ("T02", "T04")):
                    raise ValueError("no eligible static support for one or more task families")
                cases.append(dict(system=system, cluster=reg["cluster"], seq_hash=reg["seq_hash"], track=track,
                    replica=replica, pdb=str(pdb.relative_to(atlas_root)), pdb_sha256=_digest(pdb),
                    xtc=str(xtc.relative_to(atlas_root)), xtc_stat=_tag(xtc), queries=queries))
            except (OSError, ValueError, RuntimeError) as exc:
                failures.append(dict(system=system, track=track, detail=str(exc)))
    if train_clusters & validation_clusters:
        raise ValueError("training and unseen development protein tracks share sequence groups")
    return {
        "schema": "prism-benchmark-task-coverage-v1",
        "dataset": "ATLAS",
        "purpose": "development coverage only on previously opened protein/replica tracks",
        "parent_hashes": {str(p.relative_to(ROOT)): _digest(p) for p in INPUTS},
        "seed": None,
        "stride_ns": STRIDE_NS,
        "history_ns": HISTORY_NS,
        "horizon_ns": HORIZON_NS,
        "window_rule": "full history and future; step = history frames plus horizon frames",
        "selection": {
            "T02": "phi and psi from static topology at 1/3 and 2/3 of candidates, peptide bond <= 0.20 nm",
            "T04": "four disjoint same-chain centroid pairs nearest 0.8 nm within 0.15 nm, "
                   "sequence separation >=4, both formation and break; static PDB only",
            "atom_selector_index": "zero-based ATLAS topology residue index, unique within source topology",
        },
        "reference": {"source": "static PDB, no trajectory frames read for task selection", "periodic": False},
        "risk": "opposite strict inequality for both final history frames, equality belongs to neither state",
        "event": "first strict crossing sustained for two future frames, full dwell required",
        "coverage_gate": {"min_event_proteins": 10, "min_nonoverlapping_event_windows": 50},
        "cases": cases,
        "freeze_failures": failures,
    }


def _case_coverage(atlas_root, case, protocol):
    pdb = atlas_root / case["pdb"]
    if _digest(pdb) != case["pdb_sha256"] or _tag(atlas_root / case["xtc"]) != case["xtc_stat"]:
        raise ValueError("frozen trajectory or reference metadata changed")
    replica = data.inspect_atlas(pdb, case["replica"])
    if sha256(replica.sequence.encode()).hexdigest() != case["seq_hash"]:
        raise ValueError("topology sequence differs from canonical registry")
    stride = round(protocol["stride_ns"] / replica.dt_ns)
    if stride < 1 or not np.isclose(stride * replica.dt_ns, protocol["stride_ns"], rtol=0, atol=1e-8):
        raise ValueError("trajectory does not match frozen physical stride")
    sampled_frames = np.arange(0, replica.n_frames, stride)
    sample = data.read_sample(replica, sampled_frames)
    if _tag(replica.path) != case["xtc_stat"]:
        raise ValueError("trajectory metadata changed during read")
    top = data.atlas_topology(pdb)
    atoms = list(top.atoms)
    structure = Structure(
        xyz_nm=sample.xyz_nm.astype(float),
        mass=np.array([atom.element.mass for atom in atoms]),
        residue_index=np.array([atom.residue.index for atom in atoms]),
        residue_name=np.array([atom.residue.name for atom in atoms]),
        atom_name=np.array([atom.name for atom in atoms]),
        chain_id=np.array([atom.residue.chain.chain_id or "" for atom in atoms]),
        element=np.array([atom.element.symbol for atom in atoms]),
    )
    rows = []
    for query in case["queries"]:
        task = parse_task(query["task"])
        starts = list(window_origins(len(sampled_frames), task.protocol.history_frames, task.horizon_frames))
        values = execute(task.observable, structure)
        if not starts or not np.isfinite(values).all():
            raise ValueError(f"no valid complete windows for {task.id}")
        result = {"task_id": task.id, "family": query["family"], "kind": query["kind"],
                  "metric": query["metric"], "candidate_windows": len(starts)}
        if query["family"] == "T02":
            motion = [circular_energy(np.full((1, task.horizon_frames), values[s]),
                                      label_future(task, values, s).values) for s in starts]
            result.update(eligible_starts=starts, persistence_circular_energy=motion)
        else:
            result["risk_windows"] = contact_windows(values, starts, task)
        rows.append(result)
    return dict(system=case["system"], cluster=case["cluster"], track=case["track"], replica=case["replica"],
                source_file=case["xtc"], native_stride_ns=replica.dt_ns,
                clock_origin_ns=replica.time_origin_ns, sampled_frames=len(sampled_frames), queries=rows)


def summarize(cases, gate):
    """Keep replica, protein, and per-query window counts separate."""
    groups = defaultdict(lambda: {"proteins": set(), "clusters": set(), "replicas": set(), "queries": set(),
        "candidate_windows": 0, "eligible_windows": 0, "events": 0, "event_proteins": set(),
        "event_replicas": set(), "event_origin_windows": set()})
    for case in cases:
        for row in case["queries"]:
            families = ["T04", f'T04_{row["kind"]}'] if row["family"] == "T04" else [row["family"]]
            for family in families:
                group = groups[case["track"], family]
                system = case["system"]
                replica = (system, case["replica"])
                group["proteins"].add(system)
                group["clusters"].add(case["cluster"])
                group["replicas"].add(replica)
                group["queries"].add((system, row["task_id"]))
                group["candidate_windows"] += row["candidate_windows"]
                group["eligible_windows"] += len(row.get("eligible_starts", row.get("risk_windows", [])))
                events = [w["start"] for w in row.get("risk_windows", []) if w["event_lead"] is not None]
                if events:
                    group["events"] += len(events)
                    group["event_origin_windows"].update((system, case["replica"], start) for start in events)
                    group["event_proteins"].add(system)
                    group["event_replicas"].add(replica)
    reports = {}
    for (track, family), group in sorted(groups.items()):
        report = {key: len(v) if isinstance(v, set) else v for key, v in group.items()}
        if family.startswith("T04"):
            report["coverage_gate_met"] = (
                report["event_proteins"] >= gate["min_event_proteins"]
                and report["event_origin_windows"] >= gate["min_nonoverlapping_event_windows"]
            )
        reports.setdefault(track, {})[family] = report
    return reports


def measure(atlas_root, protocol_path):
    protocol = json.loads(protocol_path.read_bytes())
    if protocol["schema"] != "prism-benchmark-task-coverage-v1":
        raise ValueError("unknown frozen protocol")
    if any(_digest(ROOT / file) != value for file, value in protocol["parent_hashes"].items()):
        raise ValueError("frozen protocol parent artifacts changed")
    start = perf_counter()
    rows, failures = [], []
    for case in protocol["cases"]:
        tick = perf_counter()
        try:
            row = _case_coverage(atlas_root, case, protocol)
            rows.append(dict(row, seconds=perf_counter() - tick))
        except (OSError, ValueError, RuntimeError) as exc:
            failures.append(dict(system=case["system"], track=case["track"], detail=str(exc)))
    files = [Path(__file__).resolve(), ROOT / "prism/data.py",
             *(ROOT / f"prism/v2/{name}.py" for name in ("labels", "operators", "taskspec"))]
    return dict(schema=protocol["schema"], protocol_sha256=_digest(protocol_path),
        code_commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        source_sha256={str(path.relative_to(ROOT)): _digest(path) for path in files}, rows=rows,
        summary=summarize(rows, protocol["coverage_gate"]),
        freeze_failures=protocol["freeze_failures"], failures=failures, elapsed_s=perf_counter() - start)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "measure"))
    parser.add_argument("--output", type=Path, default=DEST)
    options = parser.parse_args()
    dataset = Path(tomllib.loads((ROOT / "configs/local.toml").read_text())["paths"]["atlas"])
    config = options.output / "task_coverage_atlas_t02_t04_config.json"
    if options.action == "freeze":
        _write(config, freeze_protocol(dataset))
        print(config, _digest(config), flush=True)
        return
    result_path = options.output / "task_coverage_atlas_t02_t04_raw.json"
    result = measure(dataset, config)
    _write(result_path, result)
    print(result_path, _digest(result_path), flush=True)
    print(json.dumps(result["summary"], sort_keys=True))
    if result["freeze_failures"] or result["failures"]:
        raise SystemExit("coverage contains recorded failures")


if __name__ == "__main__":
    main()
