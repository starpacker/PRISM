from dataclasses import replace

import numpy as np
import pytest

from prism.v2.operators import Structure
from prism.v2.taskspec import parse_task


def _structure():
    coords = np.array([[0., 0, 0], [1., 0, 0], [1., 1, 0], [1., 1, 1], [2., 0, 0], [4., 0, 0]])
    return Structure(
        xyz_nm=np.stack([coords, coords + 0.4]),
        mass=np.array([14., 12., 12., 16., 12., 12.]),
        residue_index=np.array([2, 2, 10, 10, 2, 10]),
        residue_name=np.array(["ALA", "ALA", "GLY", "GLY", "ALA", "GLY"]),
        atom_name=np.array(["N", "CA", "C", "O", "CA", "CA"]),
        chain_id=np.array(["A", "A", "A", "A", "B", "B"]),
        element=np.array(["N", "C", "C", "O", "C", "C"]),
    )


def _task(observable, unit, **extra):
    return parse_task(dict(id="fixture", observable=observable,
                           prediction={"type": "path", "unit": unit, "horizon_ns": 0.2},
                           protocol={"observed_history_ns": 0.1, "stride_ns": 0.1}, **extra))


def test_same_topology_task_swap_changes_the_bound_atoms_and_values():
    from prism.v2.query_projector import project_query

    structure = _structure()
    left = _task(dict(op="distance", a="A:2:CA", b="A:10:O", quantize=-1), "nm")
    right = _task(dict(op="distance", a="B:2:CA", b="B:10:CA", quantize=-1), "nm")
    first, second = [project_query(task, structure) for task in (left, right)]

    assert first.mapping.variables[0].node == left.observable
    assert first.atom_indices == (1, 3)
    assert first.operand_atom_indices == ((1,), (3,))
    assert first.atom_indices_by_variable == {"target": (1, 3)}
    assert second.atom_indices == (4, 5)
    np.testing.assert_allclose(first.values, [[np.sqrt(2)], [np.sqrt(2)]])
    np.testing.assert_allclose(second.values, [[2.], [2.]])
    assert first.mapping_hash != second.mapping_hash
    assert first.binding_hash != second.binding_hash
    assert first.stored_scalar_count == 2
    assert first.required_coordinate_scalars == 12
    assert first.supplied_coordinate_scalars == 36
    altered = replace(structure, xyz_nm=structure.xyz_nm + 1.2)
    assert project_query(left, altered).binding_hash == first.binding_hash


def test_torsion_group_contact_and_gyration_keep_their_physical_semantics():
    from prism.v2.query_projector import project_query

    structure = _structure()
    torsion = _task(dict(op="torsion", a="A:2:N", b="A:2:CA", c="A:10:C", d="A:10:O"), "rad")
    contacts = _task(dict(op="contact_fraction", a="A:2", b="B:2:CA", cutoff_nm=1.1), "ratio")
    size = _task(dict(op="gyration", mass_weighted=True), "nm")
    angle, network, global_size = [project_query(task, structure) for task in (torsion, contacts, size)]

    assert angle.atom_indices == (0, 1, 2, 3)
    np.testing.assert_allclose(angle.values[:, 0], [np.pi / 2, np.pi / 2])
    assert network.atom_indices == (0, 1, 4)
    assert network.operand_atom_indices == ((0, 1), (4,))
    np.testing.assert_allclose(network.values[:, 0], [.5, .5])
    assert global_size.atom_indices == tuple(range(6))
    assert global_size.required_coordinate_scalars == global_size.supplied_coordinate_scalars
    center = np.average(structure.xyz_nm, weights=structure.mass, axis=1)
    radius = np.sqrt(np.average(((structure.xyz_nm - center[:, None]) ** 2).sum(-1),
                                axis=1, weights=structure.mass))
    np.testing.assert_allclose(global_size.values[:, 0], radius)


def test_compound_task_preserves_ordered_operand_support():
    from prism.v2.query_projector import project_query

    node = dict(op="add", a=dict(op="distance", a="A:10:C", b="A:10:O", quantize=-1),
                b=dict(op="distance", a="B:2:CA", b="B:10:CA", quantize=-1))
    bound = project_query(_task(node, "nm"), _structure())
    assert bound.atom_indices == (2, 3, 4, 5)
    assert bound.operand_atom_indices == ((2,), (3,), (4,), (5,))
    np.testing.assert_allclose(bound.values, [[3.], [3.]])


def test_positional_task_binds_first_residue_within_chain():
    from prism.v2.query_projector import project_query

    point = {"op": "center", "select": {"chain": "B", "position": 0, "name": "CA"}}
    task = _task(dict(op="distance", a=point, b="B:10:CA", quantize=-1), "nm")
    bound = project_query(task, _structure())
    assert bound.atom_indices == (4, 5)
    np.testing.assert_allclose(bound.values, [[2.], [2.]])


def test_missing_and_ambiguous_operands_are_reported_without_centroid_guess():
    from prism.v2.query_projector import project_query

    structure = _structure()
    for left, message in (
        (":2:CA", "ambiguous"),
        ("A:99:CA", "matches no atom"),
        ({"op": "center", "select": {"chain": "A", "residues": [2, 99]}}, "residue"),
        ({"op": "center", "select": {"residues": [2], "positions": [99]}}, "position 99"),
    ):
        task = _task(dict(op="distance", a=left, b="B:10:CA"), "nm")
        with pytest.raises(ValueError, match=message):
            project_query(task, structure)
    duplicate = replace(structure, atom_name=np.array(["CA", "CA", "C", "O", "CA", "CA"]))
    task = _task(dict(op="distance", a="A:2:CA", b="B:10:CA"), "nm")
    with pytest.raises(ValueError, match="ambiguous"):
        project_query(task, duplicate)


def test_projector_refuses_excess_history_and_nonfinite_projected_geometry():
    from prism.v2.query_projector import project_query

    structure = _structure()
    task = _task(dict(op="gyration"), "nm")
    three_frames = replace(structure, xyz_nm=np.concatenate([structure.xyz_nm, structure.xyz_nm[:1]]))
    with pytest.raises(ValueError, match="observation"):
        project_query(task, three_frames)
    narrow = _task(dict(op="gyration"), "nm", budget={"max_history_ns": 0.05})
    with pytest.raises(ValueError, match="budget"):
        project_query(narrow, structure)
    collapsed = replace(structure, xyz_nm=np.zeros_like(structure.xyz_nm))
    torsion = _task(dict(op="torsion", a="A:2:N", b="A:2:CA", c="A:10:C", d="A:10:O"), "rad")
    with pytest.raises(ValueError, match="nonfinite"):
        project_query(torsion, collapsed)
