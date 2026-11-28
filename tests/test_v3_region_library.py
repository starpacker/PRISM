from dataclasses import replace

import numpy as np

from prism.v2.operators import Structure, atom, contact_fraction, distance, execute
from prism.v2.taskspec import parse_task
from prism.v3.region_library import RegionLibrary, physical_key


def backbone_reference():
    t = np.arange(18, dtype=float)
    ca = np.column_stack((.13*t, .08*np.sin(t), .1*np.cos(t)))
    offsets = np.array([[-.05, .04, 0.], [0., 0., 0.], [.055, -.025, .02]])
    xyz = (ca[:, None] + offsets).reshape(-1, 3)
    return Structure(xyz[None], np.ones(len(xyz)), np.repeat(t.astype(int), 3),
                     np.full(len(xyz), "ALA"), np.tile(["N", "CA", "C"], len(t)),
                     np.full(len(xyz), "A"), np.tile(["N", "C", "C"], len(t)))


def task():
    return parse_task(dict(id="span", observable={"op": "distance", **{
        letter: {"op": "center", "select": {"residues": [residue], "names": ["CA"]}}
        for letter, residue in (("a", 4), ("b", 10))}},
        prediction=dict(type="path", unit="nm", horizon_ns=5.)))


def test_local_bank_has_bound_torsions_and_multiresidue_nonlocal_contacts():
    reference = backbone_reference()
    additions = RegionLibrary(reference).augment(task(), ())
    assert any(c.name == "anchor_psi" and set(reference.residue_index[list(c.atoms)]) == {4, 5}
               for c in additions)
    nonlocal_contacts = [c for c in additions if c.name == "nonlocal_segment_contact"]
    assert nonlocal_contacts and all(len(c.atoms) == 6 for c in nonlocal_contacts)
    assert all(np.isfinite(execute(c.node, reference)).all() for c in additions)
    keys = [physical_key(c.node, reference) for c in additions]
    assert len(keys) == len(set(keys)) and physical_key(task().observable, reference) not in keys


def test_physical_point_distance_and_soft_contact_cannot_count_as_two_variables():
    reference = backbone_reference()
    a, b = (atom(chain="A", resseq=i, name="CA") for i in (4, 10))
    assert physical_key(distance(a, b), reference) == physical_key(contact_fraction(b, a, softness_nm=.15), reference)
    group = atom(chain="A", resseq=[4, 5, 6], name="CA")
    assert physical_key(distance(group, b), reference) != physical_key(contact_fraction(group, b, softness_nm=.15), reference)


def test_rigid_transform_does_not_change_bound_program_order():
    reference = backbone_reference()
    transformed = replace(reference, xyz_nm=reference.xyz_nm[..., (1, 2, 0)] + np.array([3., -2., 5.]))
    first = RegionLibrary(reference).augment(task(), ())
    second = RegionLibrary(transformed).augment(task(), ())
    assert tuple(c.node for c in first) == tuple(c.node for c in second)
    np.testing.assert_allclose([c.reference_value for c in first], [c.reference_value for c in second], atol=1e-12)
