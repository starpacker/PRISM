"""Tests for the v2 typed operator grammar (design v2.0 §2)."""
import numpy as np
import pytest

from prism.v2 import operators as ops


def _structure(xyz=None):
    xyz = np.array(xyz if xyz is not None else
                   [[[0., 0, 0], [1.5, 0, 0], [3.0, 0, 0], [4.5, 0, 0]],
                    [[0., 0, 0], [1.4, 0, 0], [3.1, 0, 0], [4.4, 0, 0]]])
    n = xyz.shape[1]
    return ops.Structure(
        xyz_nm=xyz,
        mass=np.ones(n),
        residue_index=np.arange(n),
        residue_name=np.array(["ALA"] * n),
        atom_name=np.array(["CA"] * n),
        chain_id=np.array(["A"] * n),
        element=np.array(["C"] * n),
    )


def test_distance_is_rigid_invariant_and_quantized():
    s = _structure()
    d = ops.distance(ops.atom(chain="A", resseq=0), ops.atom(chain="A", resseq=3))
    values = ops.execute(d, s)
    assert values.shape == (2,)
    np.testing.assert_allclose(values, [4.5, 4.4])
    rotated = s.xyz_nm @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]) + 5.0
    np.testing.assert_allclose(ops.execute(d, _structure(rotated)), values)


def test_unit_type_errors_are_rejected_at_compile_time():
    a = ops.atom(chain="A", resseq=0)
    b = ops.atom(chain="A", resseq=1)
    dist = ops.distance(a, b)
    ang = ops.angle(a, b, ops.atom(chain="A", resseq=2))
    with pytest.raises(TypeError):
        ops.combine("add", dist, ang)


def test_torsion_sign_flips_under_reflection():
    xyz = np.array([[[0., 0, 0], [1., 0, 0], [1., 1., 0], [1., 1., 1.]]])
    t = ops.torsion(*(ops.atom(chain="A", resseq=i) for i in range(4)))
    v = ops.execute(t, _structure(xyz))[0]
    mirrored = xyz * np.array([1, 1, -1])
    vm = ops.execute(t, _structure(mirrored))[0]
    assert np.sign(v) == -np.sign(vm)
    assert abs(abs(v) - abs(vm)) < 1e-9


def test_gyration_matches_direct_computation():
    s = _structure()
    rg = ops.execute(ops.gyration(mass_weighted=False), s)
    x = s.xyz_nm[0]
    expected = np.sqrt(((x - x.mean(0)) ** 2).sum(1).mean())
    np.testing.assert_allclose(rg[0], expected, rtol=1e-12)


def test_selector_outside_topology_is_rejected():
    with pytest.raises(ValueError):
        ops.atom(chain="Z", resseq=99).args[0].mask(_structure())


def test_positional_selectors_bind_topology_order_within_the_selected_chains():
    base = _structure(np.zeros((1, 6, 3)))
    structure = ops.Structure(
        base.xyz_nm, base.mass, np.array([2, 2, 10, 10, 10, 2]), base.residue_name,
        np.array(["N", "CA", "C", "CA", "O", "CA"]), np.array(["B", "B", "B", "A", "A", "A"]),
        base.element,
    )
    global_first = ops.Selector(positions=(0,))
    chain_first = ops.Selector(chains=("A",), positions=(0,))
    named = ops.Selector(residues=(10,))
    np.testing.assert_array_equal(np.flatnonzero(global_first.mask(structure)), [0, 1])
    np.testing.assert_array_equal(np.flatnonzero(chain_first.mask(structure)), [3, 4])
    np.testing.assert_array_equal(np.flatnonzero(named.mask(structure)), [2, 3, 4])
    with pytest.raises(ValueError, match="matches no atom"):
        ops.Selector(positions=(1,), names=("CA",)).mask(structure)


def test_mapping_hash_is_stable_and_order_sensitive():
    a = ops.Variable("d", ops.distance(ops.atom(chain="A", resseq=0),
                                       ops.atom(chain="A", resseq=3)))
    b = ops.Variable("r", ops.gyration())
    m1 = ops.MappingSpec((a, b))
    m2 = ops.MappingSpec((a, b))
    m3 = ops.MappingSpec((b, a))
    assert m1.hash == m2.hash
    assert m1.hash != m3.hash
    assert m1.dim == 2
    proj = m1.project(_structure())
    assert proj.shape == (2, 2)


def test_compile_mapping_round_trips_json_form():
    spec = {"variables": [
        {"id": "t", "node": {"op": "torsion",
                             "a": ["A:0:CA"], "b": ["A:1:CA"],
                             "c": ["A:2:CA"], "d": ["A:3:CA"]}},
    ]}
    mapping = ops.compile_mapping(spec)
    assert mapping.dim == 1
    assert mapping.variables[0].node.out_type == "scalar"


def test_point_node_cannot_be_mapping_output():
    with pytest.raises(ValueError):
        ops.Variable("p", ops.atom(chain="A", resseq=0))
    with pytest.raises(TypeError):
        ops.execute(ops.atom(chain="A", resseq=0), _structure())


def test_contact_fraction_bounds():
    xyz = np.array([[[0., 0, 0], [0.1, 0, 0], [5.0, 0, 0], [5.1, 0, 0]]])
    a = ops.atom(chain="A", resseq=0)
    b = ops.atom(chain="A", resseq=2)
    # only the first point of each support: distance 5 nm > cutoff 0.8
    frac = ops.execute(ops.contact_fraction(a, b, cutoff_nm=0.8), _structure(xyz))
    assert frac[0] == 0.0
    near = ops.execute(ops.contact_fraction(a, ops.atom(chain="A", resseq=1), cutoff_nm=0.8),
                       _structure(xyz))
    assert near[0] > 0.0


def test_signed_dihedral_matches_mdtraj_and_is_invariant_to_length_units():
    import mdtraj as md
    rng = np.random.default_rng(1742)
    xyz = rng.normal(scale=.15, size=(40, 4, 3))
    program = ops.torsion(*(ops.atom(chain="A", resseq=i) for i in range(4)))
    native = md.compute_dihedrals(md.Trajectory(xyz=xyz, topology=None), [[0, 1, 2, 3]], periodic=False)[:, 0]
    for scale in (.1, 1., 10.):
        result = ops.execute(program, _structure(xyz * scale))
        np.testing.assert_allclose(np.angle(np.exp(1j * (result-native))), 0, atol=1e-6)


def test_torsion_with_degenerate_plane_raises():
    program = ops.torsion(*(ops.atom(chain="A", resseq=i) for i in range(4)))
    with pytest.raises(ValueError, match="torsion"):
        ops.execute(program, _structure())
