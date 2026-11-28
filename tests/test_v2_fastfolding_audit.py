import numpy as np
import pytest

from prism.v2.fastfolding_audit import audit_snapshot_runs, verify_clock


def _write_pdb(path, names):
    atoms = [
        f"ATOM  {i:5d} {name:>4s} ALA A   1    {1.2*i:8.3f}{2.3:8.3f}{3.4:8.3f}"
        f"  1.00  0.00           {name[0]}  \n"
        for i, name in enumerate(names, 1)
    ]
    path.write_text("TITLE     MDANALYSIS FRAME 0: Created by PDBWriter\n" + "".join(atoms) + "END\n")


def test_inventory_does_not_equate_filename_numbers_with_a_clock(tmp_path):
    directory = tmp_path / "Fixture-0-protein"
    frames = directory / "complex"
    frames.mkdir(parents=True)
    names = ["N", "CA", "C", "O", "H"]
    _write_pdb(directory / f"{directory.name}_ref.pdb", names)
    _write_pdb(frames / f"{directory.name}_frame0.pdb", names)
    _write_pdb(frames / f"{directory.name}_frame1.pdb", names)
    _write_pdb(frames / f"{directory.name}_frame3.pdb", names[:-1])
    probes = {directory.name: [0, 2]}

    result = audit_snapshot_runs(tmp_path, probes, probe_frames=2, workers=1)

    run, = result
    assert run["reference"]["atom_count"] == 5
    assert run["reference"]["complete_backbone_residues"] == 1
    assert run["reference"]["hydrogen_count"] == 1
    assert run["probes"][0]["complete_numbering"]
    assert run["probes"][0]["consistent_reference_atom_keys"]
    assert run["probes"][1]["missing_indices"] == [2]
    assert not run["probes"][1]["consistent_reference_atom_keys"]
    assert run["physical_time_grid_ns"] is None
    assert run["independent_parent_id"] is None
    assert not run["admissible_for_timed_windows"]


def test_clock_reconciles_xtc_and_sidecar_without_ignoring_middle_gaps():
    regular = np.array([0, .01, .02, .03])
    steps = np.array([0, 5000, 10000, 15000])
    clock = verify_clock(regular, steps, regular, .01, 5000)
    assert clock == {"frames": 4, "first_time_ns": 0., "last_time_ns": .03, "native_dt_ns": .01}

    with pytest.raises(ValueError, match="clock"):
        verify_clock(np.array([0, .01, .01, .03]), steps, regular, .01, 5000)
    with pytest.raises(ValueError, match="steps"):
        verify_clock(regular, np.array([0, 5000, 12000, 15000]), regular, .01, 5000)
    with pytest.raises(ValueError, match="clock"):
        verify_clock(regular, steps, np.array([0, .01, .02, .04]), .01, 5000)


def test_author_atom_name_collision_is_reported_with_distinct_serials(tmp_path):
    directory = tmp_path / "Fixture-0-protein"
    frames = directory / "complex"
    frames.mkdir(parents=True)
    names = ["N", "CA", "C", "O", "H", "H"]
    _write_pdb(directory / f"{directory.name}_ref.pdb", names)
    for index in (0, 1):
        _write_pdb(frames / f"{directory.name}_frame{index}.pdb", names)

    run, = audit_snapshot_runs(tmp_path, {}, probe_frames=2, workers=1)

    assert run["reference"]["atom_count"] == 6
    assert run["reference"]["author_atom_key_collision_count"] == 1
    assert run["probes"][0]["consistent_reference_atom_keys"]
