import numpy as np

from prism.v2.operators import MappingSpec, Variable

from test_sidechain_proposer import structure


def test_layout_pairs_use_the_same_three_physical_slots_and_obey_task_budget():
    from prism.v2.layout_proposer import action_pairs, retained, choose_layout
    from prism.v2.sidechain_proposer import expanded_bank
    from prism.v2.taskspec import Budget

    candidates = expanded_bank(structure(), limit=4)
    order = np.arange(5)[::-1]
    assert action_pairs(candidates, order, Budget(max_dim=1), .1) == ()
    pairs = action_pairs(candidates, order, Budget(), .1)
    assert len(pairs) == 20 and all(a != b for a, b in pairs)
    assert retained((4,)) == (3,)
    assert retained((4, 1)) == (2, 1)
    assert choose_layout(4, [(4, 1), (1, 2)], [.1, .3], .2) == ((1, 2), "BUNDLE")
    assert choose_layout(4, [(4, 1)], [.3], .2) == ((4, 1), "ADD")
    assert choose_layout(4, [(4, 1)], [.1], .2) == ((4,), "STOP")
    assert all(Budget().allows(MappingSpec(tuple(Variable(f"z{i}", candidates[j].node)
                                                          for i, j in enumerate(pair))), .1) for pair in pairs)


def test_two_coordinate_probe_uses_a_single_history_sample_for_second_coordinate():
    from prism.v2.layout_proposer import layout_history

    series = np.arange(40, dtype=float).reshape(2, 10, 2)
    result = layout_history(series, ((0, 1),), np.array([3, 8]))
    assert result.shape == (1, 2, 6)
    assert np.array_equal(result[0, 0], np.r_[series[0, 3], series[0, 2], series[1, 3]])


def test_bounded_training_gain_limits_near_constant_geometry_outlier_leverage():
    from scripts.v2_fit_robust_layout import bounded_gain

    assert np.allclose(bounded_gain([2, 0, 1], [1, 0, 3]), [1/3, 0, -.5])
    assert np.allclose(bounded_gain([2e9, 1e-9], [1e9, 3e-9]), [1/3, -.5])
