import importlib.util

import mdtraj as md
import numpy as np
import pytest

from prism.v2.taskspec import parse_task


MODULE = "scripts.v2_benchmark_task_coverage"


def test_coverage_entrypoint_exists():
    assert importlib.util.find_spec(MODULE) is not None


def test_window_origins_leave_nonoverlapping_support_and_future():
    from scripts.v2_benchmark_task_coverage import window_origins

    assert list(window_origins(47, 4, 7)) == [3, 14, 25, 36]


def test_contact_events_require_observed_opposite_state_and_future_dwell():
    from scripts.v2_benchmark_task_coverage import contact_windows

    values = np.array([0.9, 0.9, 0.7, 0.7, 0.8, 0.8, 0.9, 0.9, 0.7, 0.8])
    windows = contact_windows(values, [1, 5, 7], contact_task("below", 2))
    assert windows == [{"start": 1, "event_lead": 1}, {"start": 7, "event_lead": None}]


def test_contact_breaks_and_last_confirmable_onset_use_observable_time_only():
    from scripts.v2_benchmark_task_coverage import contact_windows

    values = np.array([0.7, 0.7, 0.8, 0.9, 0.9])
    assert contact_windows(values, [1], contact_task("above", 3)) == [
        {"start": 1, "event_lead": 2}
    ]


def test_circular_energy_wraps_angles_and_is_ensemble_scored():
    from scripts.v2_benchmark_task_coverage import circular_energy

    assert circular_energy([[np.pi]], [-np.pi]) == pytest.approx(0, abs=1e-14)
    assert circular_energy([[0], [np.pi]], [0]) == pytest.approx(0.5)


def test_event_coverage_gate_deduplicates_shared_trajectory_origins():
    from scripts.v2_benchmark_task_coverage import summarize

    rows = [{"system": "domain", "cluster": "group", "replica": 1, "track": "validation_protein",
             "queries": [
                 {"family": "T04", "kind": "formation", "task_id": f"pair_{pair}",
                  "candidate_windows": 2, "risk_windows": [{"start": 20, "event_lead": 4}]}
                 for pair in range(3)
             ]}]
    gate = {"min_event_proteins": 1, "min_nonoverlapping_event_windows": 2}
    report = summarize(rows, gate)["validation_protein"]["T04"]
    assert report["events"] == 3
    assert report["event_origin_windows"] == 1
    assert not report["coverage_gate_met"]


def test_topology_queries_register_unambiguous_ordered_backbone_and_two_event_directions():
    from scripts.v2_benchmark_task_coverage import build_queries

    topology = md.Topology()
    chain = topology.add_chain("A")
    xyz = []
    previous_c = None
    for index in range(9):
        residue = topology.add_residue("ALA", chain, resSeq=20 + index)
        atoms = [
            topology.add_atom(name, element, residue)
            for name, element in [("N", md.element.nitrogen), ("CA", md.element.carbon), ("C", md.element.carbon)]
        ]
        topology.add_bond(atoms[0], atoms[1])
        topology.add_bond(atoms[1], atoms[2])
        if previous_c is not None:
            topology.add_bond(previous_c, atoms[0])
        previous_c = atoms[-1]
        base = index * 0.18
        xyz.extend([[base, 0., 0.], [base + 0.06, 0.06, 0.], [base + 0.12, 0., 0.06]])
    queries = build_queries(md.Trajectory(np.asarray([xyz]), topology))
    dihedrals = [query for query in queries if query["family"] == "T02"]
    contacts = [query for query in queries if query["family"] == "T04"]
    assert {query["kind"] for query in dihedrals} == {"phi", "psi"}
    assert len(dihedrals) == 4
    assert all(len(query["atom_indices"]) == 4 for query in dihedrals)
    assert contacts
    assert {query["task"]["prediction"]["direction"] for query in contacts} == {"above", "below"}
    assert all(abs(a - b) >= 4 for a, b in (query["residue_indices"] for query in contacts))


def contact_task(direction, horizon):
    center = {"op": "center", "select": [0]}
    return parse_task({
        "observable": {"op": "distance", "a": center, "b": center},
        "prediction": {"unit": "nm", "type": "first_passage", "horizon_ns": horizon,
                       "dwell_ns": 2, "direction": direction, "threshold": 0.8},
        "protocol": {"stride_ns": 1, "observed_history_ns": 1},
    })
