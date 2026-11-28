"""Extend the clock-verified CLN025 development windows to 100 ns."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import traceback

import mdtraj as md
import numpy as np

from prism.gating import sustained_visits
from prism.v2.fastfolding_audit import _pdb_atom_keys
from scripts import v2_fastfolding_clock_link as linked


PARENT_CONFIG_SHA = "872df609a41e8e99bd596a4625951475b0096d136faad38966fdbea2e8d415ae"
PARENT_RESULT_SHA = "a98ab2b92cb20919782add9ada92f7a5a7ecda803eb95b38d8b2bb196cf59735"
PRIMARY_HORIZON_NS = 20
COVERAGE_HORIZON_NS = 100


def horizon_label(times, states, horizon, dwell):
    """Apply the original core-state dwell on a complete, separately declared horizon."""
    times, states = np.asarray(times), np.asarray(states)
    origin = int(np.searchsorted(times, -1e-9))
    stop = int(np.searchsorted(times, horizon + 1e-9, side="right"))
    if times.shape != states.shape or origin >= len(times) or abs(times[origin]) > 1e-9:
        raise ValueError("expected the origin frame at physical time zero")
    complete = bool(times[-1] + 1e-9 >= horizon)
    eligible = bool(states[origin] == "A")
    result = dict(complete=complete, eligible=eligible, hit=False)
    if complete and eligible:
        visits = sustained_visits(states[origin:stop], times[origin:stop], "B", dwell)
        if visits:
            enter = visits[0]["enter_ns"]
            confirmed = int(np.searchsorted(times, enter + dwell - 1e-9))
            result.update(hit=True, enter_ns=enter, confirmed_ns=float(times[confirmed]))
    return result


def freeze(path, workers):
    config_record, result_record = (linked._record(p) for p in (linked.CONFIG, linked.RESULT))
    parent, previous = (json.loads(p.read_bytes()) for p in (linked.CONFIG, linked.RESULT))
    if (config_record["sha256"] != PARENT_CONFIG_SHA or result_record["sha256"] != PARENT_RESULT_SHA
            or previous["config"] != config_record):
        raise ValueError("the frozen CLN025 linkage archive changed")
    starts = parent["candidate_first_frames"]
    dt = parent["step_ps"]
    frames = (parent["observation_ns"] + COVERAGE_HORIZON_NS) * 1000 // dt + 1
    if (len(starts) != len(previous["windows"]) or any(b - a < frames for a, b in zip(starts, starts[1:]))
            or any(1000 * value % dt for value in (PRIMARY_HORIZON_NS, COVERAGE_HORIZON_NS))):
        raise ValueError("long windows must not overlap and both horizons must match the physical grid")
    cfg = {**parent, "schema": "prism-fastfolding-cln025-long-development-v1",
           "parents": [config_record, result_record], "forecast_ns": COVERAGE_HORIZON_NS,
           "event_definition_primary_horizon_ns": PRIMARY_HORIZON_NS,
           "additional_coverage_horizon_ns": COVERAGE_HORIZON_NS,
           "selection": "reuse the eight frozen time-position anchors without looking at the extended futures",
           "scope": "one original trajectory; coverage and persistence reference for candidate CLN025 events",
           "independent_replicas": 0, "workers": workers,
           "source_code": [*parent["source_code"], linked._record(Path(__file__).resolve())],
           "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    linked._save(path, cfg)
    return cfg, previous


def measure(cfg, old):
    linked._check_file_records(cfg["source_code"] + cfg["parents"] + cfg["event_definitions"]
                               + [cfg["raw_reference_pdb"]])
    reference_path = Path(cfg["raw_reference_pdb"]["path"])
    reference = reference_path.read_bytes()
    topology = md.load_topology(str(reference_path), standard_names=False)
    atom_keys = [(atom.residue.resSeq, atom.name) for atom in topology.atoms]
    stored = [(int(residue[1:5]), name.decode("ascii")) for residue, _, name, _, _, _
              in _pdb_atom_keys(reference)]
    if atom_keys != stored or len(set(stored)) != len(stored):
        raise ValueError("the registered CLN025 topology and atom order changed")
    atom_map = [dict(author_residue=str(residue), atom=name, normalized_index=i)
                for i, (residue, name) in enumerate(stored)]
    step_ns = cfg["step_ps"] / 1000
    history_steps = cfg["observation_ns"] * 1000 // cfg["step_ps"]
    future_steps = cfg["forecast_ns"] * 1000 // cfg["step_ps"]
    times = np.arange(-history_steps, future_steps + 1) * step_ns
    width = history_steps + 1
    horizons = (cfg["event_definition_primary_horizon_ns"], cfg["additional_coverage_horizon_ns"])
    old_windows = {r["first_frame"]: r for r in old["windows"]}
    rows, prefixes, futures = [], [], []

    sys.path.insert(0, str(linked.AEVUM))
    try:
        from aevum.io import read_doc
        from evaluations.when.extract import extract_states

        definitions = [read_doc(ref["path"]) for ref in cfg["event_definitions"]]
        if any(d["primary_horizon_ns"] != horizons[0] or step_ns > d["max_spacing_ns"] for d in definitions):
            raise ValueError("the CLN025 event dictionary differs from the saved protocol")
        with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
            for row, xyz in pool.map(lambda first: linked._verify_window(first, cfg, reference),
                                     cfg["candidate_first_frames"]):
                case = f"CLN025/{row['origin_frame']}"
                row["case_id"] = case
                rows.append(row)
                print(case, f"{row['verified_frames']}/{len(times)} frames", flush=True)
                if xyz is None:
                    continue
                traj = md.Trajectory(xyz / 10., topology, time=(times - times[0]) * 1000.)
                prefix, truth = {}, {}
                row["events"] = {}
                for spec in definitions:
                    name, dwell = spec["event_id"], spec["dwell_ns"]
                    labels, measurements = extract_states(traj, spec, atom_map)
                    past = old_windows[row["first_frame"]]["events"][name]
                    short = horizon_label(times, labels, old["forecast_ns"], dwell)
                    archived_frames = width + round(old["forecast_ns"] / step_ns)
                    if (any(past[k] != short[k] for k in ("complete", "eligible", "hit"))
                            or past["state_counts"] != dict(Counter(labels[:archived_frames]))):
                        raise ValueError(f"the earlier 16 ns CLN025 audit changed for {case}/{name}")
                    row["events"][name] = {str(h): horizon_label(times, labels, h, dwell) for h in horizons}
                    prefix[name] = dict(states=labels[:width],
                                        variables={k: v[:width].tolist() for k, v in measurements.items()})
                    truth[name] = dict(states=labels[width:],
                                       variables={k: v[width:].tolist() for k, v in measurements.items()})
                prefixes.append(dict(case_id=case, events=prefix))
                futures.append(dict(case_id=case, events=truth, labels=row["events"]))
    finally:
        sys.path.remove(str(linked.AEVUM))
    admitted = [row for row in rows if not row["failures"]]
    summary = {}
    for name in (d["event_id"] for d in definitions):
        summary[name] = {}
        for h in map(str, horizons):
            labels = [row["events"][name][h] for row in admitted]
            eligible = sum(label["eligible"] for label in labels)
            hits = sum(label["hit"] for label in labels)
            summary[name][h] = dict(eligible=eligible, hits=hits,
                                    no_transition_brier=hits / eligible if eligible else None)
    return rows, prefixes, futures, times, summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    args = parser.parse_args()
    paths = {name: args.out.with_suffix(f".{name}.json") for name in ("config", "prefix", "truth", "summary", "failure")}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError(args.out)
    cfg, old = freeze(paths["config"], args.workers)
    config_record = linked._record(paths["config"])
    print(config_record, flush=True)
    started = perf_counter()
    try:
        rows, prefixes, futures, times, summary = measure(cfg, old)
    except Exception:
        linked._save(paths["failure"], dict(config=config_record, error=traceback.format_exc(),
                                            elapsed_s=perf_counter() - started))
        raise
    width = 1 + cfg["observation_ns"] * 1000 // cfg["step_ps"]
    linked._save(paths["prefix"], dict(config=config_record, relative_times_ns=times[:width].tolist(), rows=prefixes))
    linked._save(paths["truth"], dict(config=config_record, relative_times_ns=times[width:].tolist(), rows=futures))
    linked._save(paths["summary"], dict(config=config_record, prefix=linked._record(paths["prefix"]),
        truth=linked._record(paths["truth"]), windows=rows, verified_frames=sum(row["verified_frames"] for row in rows),
        candidate_windows=len(rows), verified_windows=len(prefixes), independent_replicas=0,
        mother_trajectories=int(bool(prefixes)), event_coverage=summary, elapsed_s=perf_counter() - started))
    print(f"{paths['summary']}: {len(prefixes)}/{len(rows)} complete windows", summary)


if __name__ == "__main__":
    main()
