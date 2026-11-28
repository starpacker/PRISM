import numpy as np
import pytest
from mdtraj import Topology, element

from scripts import v2_compare_mdgen_atlas as compare


def test_slot_order_selects_identical_coordinates_from_source_and_atom14():
    top = Topology()
    residue = top.add_residue("GLY", top.add_chain("A"))
    for name, typ in [("CA", element.carbon), ("H", element.hydrogen), ("OXT", element.oxygen),
                      ("C", element.carbon), ("O", element.oxygen), ("N", element.nitrogen)]:
        top.add_atom(name, typ, residue)
    layout = compare.Atom14Layout.bind(top, {"GLY": ["N", "CA", "C", "O"] + [""]*10})
    source = np.arange(36).reshape(2, 6, 3)
    packed = np.zeros((2, 1, 14, 3))
    packed[:, 0, :4] = source[:, [5, 0, 3, 4]]
    measured = layout.from_atom14(packed)
    assert list(measured.atom_name) == ["N", "CA", "C", "O"]
    np.testing.assert_array_equal(measured.xyz_nm, layout.from_source(source).xyz_nm)
    with pytest.raises(ValueError):
        layout.from_atom14(np.zeros((2, 2, 14, 3)))


def test_native_timing_and_readouts_have_no_anchor_in_score():
    np.testing.assert_array_equal(compare.future_indices(91, .1, .4, .01, 3), [950, 990, 1030])
    with pytest.raises(ValueError):
        compare.future_indices(91, .1, .4, .03, 3)
    truth = np.full(12, np.pi - .01)
    estimates = np.stack((truth, np.full(12, -np.pi + .01)))
    assert compare.path_scores("T02", estimates, truth)["ensemble"] == pytest.approx(.5*np.sin(.01))
    metric = compare.path_scores("T04", np.stack((np.zeros(12), np.full(12, 2))), np.ones(12))
    assert metric == pytest.approx(dict(ensemble=.5, draw0=1))
    with pytest.raises(ValueError):
        compare.path_scores("T04", np.zeros((2, 13)), np.zeros(12))
