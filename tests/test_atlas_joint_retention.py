import numpy as np
from scripts.v2_benchmark_atlas_joint_retention import ACTIONS, action_shape, choose


def test_actions_obey_encoded_budget_and_equal_full_cap():
    for family, cap in (("T02", 6), ("T04", 4), ("T11", 4)):
        shapes = [action_shape(family, a) for a in ACTIONS]
        assert all(h * d <= cap for h, d in shapes)
        assert shapes[2][0] * shapes[2][1] == cap
        assert all(shapes[i][0] * shapes[i][1] == cap for i in (4, 6, 8))


def test_sequential_and_joint_distinguish_interacting_actions():
    # Fixed H=1 ranks bend above contact, while contact with H=2 is best overall.
    gain = np.array([0, 1, 2, 4, 5, 2, 8, 1, 3])
    assert choose(gain) == (4, 6)
    assert choose(np.zeros(9)) == (0, 0)
