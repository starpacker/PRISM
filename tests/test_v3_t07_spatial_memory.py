import numpy as np
import pytest

from prism.v3.t07_spatial_memory import ROLES, spatial_layout, spatial_signals


def test_same_loss_count_can_distinguish_a_tip_from_a_center_deficit():
    layout = spatial_layout(7, seed=42)
    loss = np.zeros((2, 3, 7), dtype=bool)
    loss[0, -1, 0] = True
    loss[1, -1, 3] = True
    np.testing.assert_array_equal(loss[0].sum(axis=-1), loss[1].sum(axis=-1))
    actual, swapped = spatial_signals(loss, layout)
    tip = ROLES.index("tip_loss")
    np.testing.assert_array_equal(actual[:, tip, -1], [.5, 0.])
    np.testing.assert_array_equal(swapped[:, tip, -1], [0., .5])


def test_persistence_depends_on_residue_correspondence_not_temporal_counts():
    layout = spatial_layout(7, seed=42)
    loss = np.zeros((2, 3, 7), dtype=bool)
    loss[0, -2:, 0] = True
    loss[1, -2, 0] = True
    loss[1, -1, 1] = True
    actual, swapped = spatial_signals(loss, layout)
    keep = ROLES.index("retained_loss")
    np.testing.assert_array_equal(actual[:, keep, 0], [0., 0.])
    np.testing.assert_array_equal(actual[:, keep, -1], [1/7, 0.])
    np.testing.assert_array_equal(swapped[:, keep, -1], [0., 1/7])


def test_contiguous_loss_preserves_counts_under_spatial_order_control():
    layout = spatial_layout(8, seed=7)
    loss = np.zeros((1, 3, 8), dtype=bool)
    loss[..., :3] = True
    actual, swap = spatial_signals(loss, layout)
    contiguous = ROLES.index("contiguous_loss")
    assert layout["order"] != list(range(8))
    np.testing.assert_array_equal(loss.sum(axis=-1), loss[..., layout["order"]].sum(axis=-1))
    assert np.all(actual[:, contiguous] == 3/8)
    assert np.all(swap[:, contiguous] <= actual[:, contiguous])


def test_no_borrowed_initial_history_and_valid_layout_support():
    with pytest.raises(ValueError, match="three"):
        spatial_signals(np.zeros((2, 2, 6), dtype=bool), spatial_layout(6, seed=7))
