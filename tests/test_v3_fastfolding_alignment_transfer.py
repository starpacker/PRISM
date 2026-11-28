"""Check the frozen cross-clock adapter and physical transfer bindings."""

import numpy as np
import pytest

from prism.v2.operators import Node, Structure, atom, distance
from prism.v2.context_projector import ContextCandidate
from scripts.v3_fastfolding_alignment_transfer import held_history, native_leads, eligible_auxiliaries


def test_hold_uses_only_earlier_native_samples_on_the_internal_grid():
    observed = np.arange(1, 12)[None, :]
    np.testing.assert_array_equal(held_history(observed, 3), [[10, 10, 11]])
    np.testing.assert_array_equal(held_history(observed, 4), [[9, 10, 10, 11]])
    with pytest.raises(ValueError, match="eleven native"):
        held_history(observed[..., :10], 3)


def test_native_leads_use_80_original_grid_frames_through_16_ns():
    generated = np.arange(1, 161)[None, :, None]
    np.testing.assert_array_equal(native_leads(generated), np.arange(2, 161, 2)[None, :])
    with pytest.raises(ValueError, match="160 internal"):
        native_leads(generated[:, :-1])


def test_auxiliary_bank_excludes_direct_distances_even_when_operands_are_swapped():
    reference = Structure(np.arange(15, dtype=float).reshape(1, 5, 3) / 4., np.ones(5),
                          np.arange(1, 6), np.repeat("ALA", 5), np.repeat("CA", 5),
                          np.repeat("A", 5), np.repeat("C", 5))
    points = [atom(chain="A", resseq=k, name="CA") for k in range(1, 6)]
    tasks = distance(points[0], points[-1]), distance(points[1], points[3])
    duplicate = distance(points[-1], points[0], quantize=-1)
    duplicate_2 = distance(points[1], points[3], quantize=-1)
    other = distance(points[0], points[3], quantize=-1)
    unsupported = Node("add", (other, other), "scalar", "nm")
    bank = tuple(ContextCandidate(str(i), s, n) for i, (n, s) in enumerate((
        (duplicate, (0, 4)), (duplicate_2, (1, 3)), (other, (0, 3)), (unsupported, (0, 3)))))
    assert eligible_auxiliaries(reference, tasks, bank) == (bank[2],)
