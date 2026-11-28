"""Check the retention boundary, physical scores, and the permutation null."""

from math import log, pi

import numpy as np
import pytest
import torch

from prism.v3.multiscale_closure import physical_fields, probe_features, shuffling_indices


def test_baseline_uses_only_the_layout_retention():
    history = np.zeros((2, 21, 3))
    history[:, :, 1] = 1.
    static = np.tile([0., 1., 1.], (2, 1))
    history[1, :17, 0] = .5
    history[1, :-1, 1] = 2.
    history[1, :, 2] = .8
    base, extra = probe_features(history, static, "target_h4")
    np.testing.assert_array_equal(base[0], base[1])
    assert not np.array_equal(extra[0], extra[1])


def test_four_slot_layouts_distinguish_last_aux_from_fourth_target():
    history = np.zeros((2, 21, 3))
    history[:, :, 1] = 1.
    static = np.tile([0., 1., 1.], (2, 1))
    history[1, -4, 0] = .5
    base_three, _ = probe_features(history, static, "target_h3")
    base_four, _ = probe_features(history, static, "target_h4")
    base_pair, _ = probe_features(history, static, "pair_h3_h1")
    np.testing.assert_array_equal(base_three[0], base_three[1])
    assert not np.array_equal(base_four[0], base_four[1])
    np.testing.assert_array_equal(base_pair[0], base_pair[1])
    history[1, -1, 1] = 2.
    base_pair, _ = probe_features(history, static, "pair_h3_h1")
    assert not np.array_equal(base_pair[0], base_pair[1])


def test_circular_density_is_periodic_and_distance_has_jacobian():
    y = torch.tensor([[[0., 2.]], [[2 * pi, 2.]]], dtype=torch.float64)
    angular = torch.zeros((2, 1, 3, 3), dtype=torch.float64)
    gaussian = torch.tensor([[[log(2), log(.25)]]] * 2, dtype=torch.float64)
    out = physical_fields(angular, gaussian, y)
    assert out.shape == (2, 1, 2)
    np.testing.assert_allclose(out[:, 0, 0], log(2 * pi))
    np.testing.assert_allclose(out[:, 0, 1], log(2 * .25) + .5 * log(2 * pi))


def test_permutation_stays_on_the_same_track_and_exchanges_clusters():
    groups = [("R2", "a"), ("R2", "a"), ("R2", "b"), ("R2", "c"),
              ("unseen", "a"), ("unseen", "b")]
    indices = shuffling_indices(groups, seed=41)
    np.testing.assert_array_equal(indices, shuffling_indices(groups, seed=41))
    for i, chosen in enumerate(indices):
        assert groups[i][0] == groups[chosen][0]
        assert groups[i][1] != groups[chosen][1]
    with pytest.raises(ValueError, match="two independent"):
        shuffling_indices([("R2", "a")], seed=41)


def test_retention_contrasts_keep_named_layouts_after_json_key_sorting():
    from prism.v3.multiscale_closure import ARMS, CAPACITIES, LAGS, LAYOUTS
    from scripts.v3_t03_multiscale_closure import TRACKS, recipe, summarize

    rows = [dict(track=t, cluster=c) for t in TRACKS for c in ("A", "B")]
    nll = {"target_h3": 3., "target_h4": 2., "pair_h3_h1": 1.}
    values = {}
    for layout, (_, aux) in LAYOUTS.items():
        shape = (len(rows), len(LAGS), 1 + aux)
        for capacity in CAPACITIES:
            for arm in ARMS:
                values[recipe(layout, capacity, arm)] = (np.full(shape, nll[layout]), np.full(shape, .5))
    config = dict(layouts=dict(sorted(LAYOUTS.items())), capacities=CAPACITIES, arms=ARMS,
                  bootstrap_seed=41, bootstrap_draws=20)
    summary = summarize(values, rows, [None] * len(rows), config)
    for track in TRACKS:
        contrast = summary[track]["retention"]["mlp"]
        assert contrast["h3_minus_h4"]["delta"] == [[1.], [1.], [1.]]
        assert contrast["h4_minus_pair"]["delta"] == [[1.], [1.], [1.]]
