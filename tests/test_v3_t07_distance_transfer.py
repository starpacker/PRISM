import numpy as np
import pytest

from scripts import v3_screen_t07_distance_transfer as run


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
