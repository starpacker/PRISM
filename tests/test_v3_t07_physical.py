from dataclasses import replace

import numpy as np

from prism.v2.operators import Structure, execute
from prism.v3.t07_physical import candidate_pairs, layout_features


def test_target_patch_candidates_are_executable_and_atom_addressed():
    t = np.arange(45)
    coords = np.c_[.9*np.cos(t*.45), .9*np.sin(t*.45), .035*t]
    ref = Structure(coords[None], np.ones(len(t)), t, np.full(len(t), "ALA"), np.full(len(t), "CA"),
                    np.full(len(t), "A"), np.full(len(t), "C"))
    target = tuple(range(3, 10))
    candidates = candidate_pairs(ref, target)
    roles = {row.role for row in candidates}
    assert {"region_span", "region_bend", "packing_contact_1", "outside_contact"} <= roles
    for row in candidates:
        assert row.node.op == row.replacement.op
        assert [len(g) for g in row.primary] == [len(g) for g in row.alternate]
        for a, b in zip(row.primary, row.alternate, strict=True):
            assert a == b or set(a).isdisjoint(b)
        assert row.primary != row.alternate
        assert np.isfinite(execute(row.node, ref)).all()
        assert np.isfinite(execute(row.replacement, ref)).all()
    changed = replace(ref, xyz_nm=ref.xyz_nm[..., (1, 2, 0)] + np.array([5., -1., 8.]))
    assert candidate_pairs(changed, target) == candidates


def test_auxiliary_features_get_exactly_the_declared_dynamic_slots():
    obs = np.array([[.0, .1, .2], [.1, .2, .0]])
    aux = np.array([[2., 3., 4.], [9., 8., 1.]])
    static = np.array([[7., 8.], [7., 9.]])
    a = layout_features(obs, aux, static, (2, 1))
    b = layout_features(obs, aux, static, (1, 2))
    np.testing.assert_array_equal(a[:, :3], [[.1, .2, 4.], [.2, .0, 1.]])
    np.testing.assert_array_equal(b[:, :3], [[.2, 3., 4.], [.0, 8., 1.]])
    np.testing.assert_array_equal(a[:, 3:], static)
