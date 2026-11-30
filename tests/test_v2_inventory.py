"""Tests for P0 inventory, registry and coverage (design v2.0 §6, §10)."""
import json
from pathlib import Path

import numpy as np
import pytest

from prism.v2 import coverage, inventory, registry


def _sys(name="x", n_frames=10001, dt=10.0, n_rep=3, temps=(), dataset="ATLAS",
         error=None):
    files = tuple(inventory.ReplicaInfo(f"/tmp/{name}_R{i}_fit.xtc", n_frames,
                                        dt, 1000, error) for i in range(n_rep))
    return inventory.SystemInfo(dataset, name, files, n_atoms=1000,
                                n_residues=100, temperatures_k=tuple(temps),
                                error=error)


def test_serialisation_round_trips_exactly():
    s = _sys("1abc_A")
    back = inventory.from_dict(json.loads(json.dumps(inventory.to_dict(s))))
    assert back == s
    assert back.n_frames_per_replica == 10001


def test_dataset_facts_reports_measured_values_only():
    systems = [_sys("a"), _sys("b")]
    facts = inventory.dataset_facts(systems)
    assert facts["n_ok"] == 2
    assert facts["duration_ns_per_replica"] == pytest.approx(100.0, abs=1e-6)
    assert facts["n_replicas"] == 3
    assert facts["frame_counts"] == [10001]


def test_dataset_facts_flags_mixed_durations_instead_of_averaging():
    a = _sys("a", n_frames=10001, dt=10.0)
    b = _sys("b", n_frames=450, dt=1000.0 / 450)
    b = inventory.SystemInfo("mdCATH", "b", b.files, n_atoms=100)
    facts = inventory.dataset_facts([a, b])
    assert isinstance(facts["duration_ns_per_replica"], list)
    assert len(facts["duration_values_ns"]) == 2


def test_file_listing_hash_changes_with_content():
    a = [_sys("a")]
    b = [_sys("a", n_frames=500)]
    assert inventory.file_listing_hash(a) != inventory.file_listing_hash(b)
    assert inventory.file_listing_hash(a) == inventory.file_listing_hash(
        [_sys("a")])


def test_count_pdb_residues_ignores_non_atom_lines(tmp_path):
    pdb = tmp_path / "t.pdb"
    pdb.write_text(
        "ATOM      1  N   ALA A   1       0.0   0.0   0.0  1.00  0.00           N\n"
        "ATOM      2  CA  ALA A   1       1.0   0.0   0.0  1.00  0.00           C\n"
        "ATOM      3  N   GLY A   2       2.0   0.0   0.0  1.00  0.00           N\n"
        "HETATM    4  O   HOH A 101       3.0   0.0   0.0  1.00  0.00           O\n"
        "END\n")
    assert inventory._count_pdb_residues(pdb) == 3


def test_is_temp_accepts_numeric_keys_only():
    assert inventory._is_temp("320")
    assert inventory._is_temp(379.0)
    assert not inventory._is_temp("_metadata")


def test_registry_status_groups_are_disjoint_and_complete():
    groups = registry.by_status()
    ids = [t.id for t in registry.TASKS]
    assert len(ids) == len(set(ids)) == 18
    flat = [i for v in groups.values() for i in v]
    assert sorted(flat) == sorted(ids)


def test_registry_declares_fastfolding_and_no_guessed_timescale():
    assert "FastFolding" in registry.required_datasets()
    t17 = next(t for t in registry.TASKS if t.id == "T17")
    assert t17.status == "blocked"
    assert "FastFolding" in t17.datasets


def _facts(**over):
    base = {
        "ATLAS": coverage.DatasetFacts("ATLAS", True, 10, 100.01, 3, True, False),
        "mdCATH": coverage.DatasetFacts("mdCATH", True, 10, 1.0, 5, True, True),
        "FastFolding": coverage.DatasetFacts("FastFolding", False),
    }
    base.update(over)
    return base


def test_facts_from_inventory_uses_shortest_when_durations_differ():
    # mdCATH frame counts vary per domain, so the inventory reports a list.
    # Coverage must not crash and must not overstate support.
    facts = coverage.facts_from_inventory(
        {"n_ok": 1, "duration_ns_per_replica": 100.01, "n_replicas": 3,
         "has_hydrogens": True},
        {"n_ok": 1, "duration_ns_per_replica": [0.95, 1.0, 0.98],
         "n_replicas": 25, "has_hydrogens": True, "has_dssp": True},
    )
    assert facts["mdCATH"].duration_ns == pytest.approx(0.95)
    assert facts["ATLAS"].duration_ns == pytest.approx(100.01)
    # a task needing 20 ns is still covered by ATLAS (100 ns), not by mdCATH
    row = coverage.evaluate_task(
        next(t for t in registry.TASKS if t.id == "T01"), facts)
    assert row["coverage_status"] == "ready"


def test_horizon_limited_only_when_no_present_dataset_covers():
    """mdCATH's 1 ns replicas must not downgrade a task ATLAS covers."""
    facts = coverage.facts_from_inventory(
        {"n_ok": 1, "duration_ns_per_replica": 100.01, "n_replicas": 3,
         "has_hydrogens": True},
        {"n_ok": 1, "duration_ns_per_replica": [0.95, 1.0], "n_replicas": 25,
         "has_hydrogens": True, "has_dssp": True},
    )
    rows = {r["task"]: r for r in coverage.table(facts)}
    assert rows["T01"]["coverage_status"] == "ready"       # ATLAS covers 50 ns
    assert rows["T05"]["coverage_status"] == "partial"     # ATLAS covers 20 ns
    assert rows["T15"]["coverage_status"] == "horizon-limited"   # mdCATH only
    assert rows["T16"]["coverage_status"] == "horizon-limited"
    assert rows["T17"]["coverage_status"] == "blocked"     # FastFolding absent
    assert rows["T14"]["coverage_status"] == "blocked"
    # the per-dataset support string must say which dataset fell short
    assert "mdCATH: horizon" in rows["T15"]["data_support"]


def test_coverage_marks_missing_dataset_blocked():
    facts = _facts(FastFolding=coverage.DatasetFacts("FastFolding", False))
    row = coverage.evaluate_task(
        next(t for t in registry.TASKS if t.id == "T17"), facts)
    assert row["coverage_status"] == "blocked"
    assert "FastFolding" in row["missing_datasets"]


def test_coverage_horizon_limited_only_when_no_dataset_covers():
    # T15 needs mdCATH at 10-100 ns, but replicas are 1 ns
    row = coverage.evaluate_task(
        next(t for t in registry.TASKS if t.id == "T15"), _facts())
    assert row["coverage_status"] == "horizon-limited"
    # T01 is covered by ATLAS even though mdCATH is too short
    row01 = coverage.evaluate_task(
        next(t for t in registry.TASKS if t.id == "T01"), _facts())
    assert row01["coverage_status"] == "ready"
    assert "mdCATH: horizon" in row01["data_support"]


def test_coverage_blocks_when_required_feature_absent():
    no_dssp = _facts(mdCATH=coverage.DatasetFacts("mdCATH", True, 10, 1.0, 5,
                                                  True, False))
    row = coverage.evaluate_task(
        next(t for t in registry.TASKS if t.id == "T07"), no_dssp)
    assert row["coverage_status"] == "blocked"
    assert "dssp" in row["missing_features"]


def test_coverage_table_covers_every_task():
    rows = coverage.table(_facts())
    assert len(rows) == len(registry.TASKS)
    assert {r["task"] for r in rows} == {t.id for t in registry.TASKS}


def _write_xtc(path, natoms, n_frames, payload_words=5):
    """Minimal but byte-exact XTC writer: 88-byte headers, padded payloads."""
    import struct

    blob = bytearray()
    for i in range(n_frames):
        header = (struct.pack(">i", 1995) + struct.pack(">i", natoms)
                  + struct.pack(">i", i) + struct.pack(">f", 10.0 * i)
                  + struct.pack(">9f", *([0.0] * 9))
                  + struct.pack(">i", natoms) + struct.pack(">f", 1000.0)
                  + struct.pack(">3i", 0, 0, 0) + struct.pack(">3i", 1, 1, 1)
                  + struct.pack(">i", 0))
        assert len(header) == 88
        payload = struct.pack(">i", payload_words * 4) + b"\0" * (payload_words * 4)
        payload += b"\0" * ((4 - len(payload) % 4) % 4)
        blob += header + payload
    path.write_bytes(bytes(blob))


def test_count_xtc_frames_matches_writer_and_flags_truncation(tmp_path):
    good = tmp_path / "good.xtc"
    _write_xtc(good, natoms=1000, n_frames=17)
    assert inventory.count_xtc_frames(good) == (17, True)

    # drop the last record entirely -> 16 whole frames and ragged EOF
    truncated = tmp_path / "bad.xtc"
    truncated.write_bytes(good.read_bytes()[:-112])
    assert inventory.count_xtc_frames(truncated) == (16, True)

    # drop only the tail of the final payload -> the length word survives, so
    # the record is counted but the walk does not land on EOF
    ragged = tmp_path / "ragged.xtc"
    ragged.write_bytes(good.read_bytes()[:-7])
    assert inventory.count_xtc_frames(ragged) == (17, False)

    empty = tmp_path / "empty.xtc"
    empty.write_bytes(b"")
    assert inventory.count_xtc_frames(empty) == (0, False)


def test_count_xtc_frames_handles_short_nine_atom_layout(tmp_path):
    import struct

    record = 56 + 12 * 9
    path = tmp_path / "short.xtc"
    path.write_bytes(struct.pack(">iif", 1995, 9, 1.0) + b"\0" * (record - 12)) * 1
    assert path.stat().st_size == record
    assert inventory.count_xtc_frames(path) == (1, True)


@pytest.mark.skipif(not Path("/liuyutian/protein_jepa/datasets/ATLAS/16pk_A/"
                             "16pk_A_prod_R1_fit.xtc").exists(),
                    reason="local ATLAS sample not available")
def test_count_xtc_frames_agrees_with_mdtraj_on_real_file():
    import mdtraj as md

    path = Path("/liuyutian/protein_jepa/datasets/ATLAS/16pk_A/"
                "16pk_A_prod_R1_fit.xtc")
    with md.open(str(path), mode="r") as f:
        expected = len(f)
    assert inventory.count_xtc_frames(path) == (expected, True)