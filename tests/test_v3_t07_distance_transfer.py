import numpy as np
import pytest

from scripts import v3_screen_t07_distance_transfer as run
from scripts import v3_screen_t07_matched_distance as matched


def test_rebinding_uses_whole_residue_address_and_exact_atom_order():
    residues = [("A", "", "11"), ("A", "", "11"), ("B", "", "11"), ("B", "", "11")]
    names = ["C", "O", "N", "HN"]
    group = [[[list(k), a] for k, a in zip(residues, names, strict=True)]]
    assert run.rebind(group, residues, names).tolist() == [[0, 1, 2, 3]]
    with pytest.raises(ValueError, match="ambiguous"):
        run.rebind(group, [*residues, residues[0]], [*names, "C"])


def test_source_replica_exclusion_keeps_a_full_held_group():
    keys = [("A", 450, 0, "Q", 2), ("A", 450, 1, "Q", 3), ("B", 450, 0, "Q", 2),
            ("B", 450, 1, "Q", 4)]
    training, held = run.membership(keys, {"A": 0, "B": 1}, 1, replica=0)
    np.testing.assert_array_equal(training, [0])
    np.testing.assert_array_equal(held, [2, 3])


def test_static_distance_matching_forbids_used_pairs_and_requires_the_tolerance():
    reference = np.zeros((12, 3))
    reference[[3, 7, 11], 0] = [.80, .31, .329]
    reference[[5, 9], 0] = -.50
    atom_map = [
        {"C": 0, "O": 1, "N": 2, "H": 3},
        {"C": 4, "O": 5, "N": 6, "H": 7},
        {"C": 8, "O": 9, "N": 10, "H": 11},
    ]
    reference[[2, 6, 10], 0] = reference[[3, 7, 11], 0]
    first = [(0, 1, 6, 7)]
    alternate, errors = matched.match(reference, atom_map, ["A", "B", "C"], [0], first, .05)
    assert alternate.tolist() == [[0, 1, 10, 11]]
    np.testing.assert_allclose(errors, [.019])
    assert matched.match(reference, atom_map, ["A", "B", "C"], [0], first, .01)[0] is None
