import numpy as np

from scripts.run_training_scale import relative_targets


def test_within_task_ranks_ignore_group_scale_and_tie_equally():
    groups = ("a", "a", "a", "b", "b", "b")
    scores = [.1, .1, .3, 5, 5, 25]
    out = relative_targets(scores, groups)
    np.testing.assert_allclose(out[:3], out[3:])
    assert out[0] == out[1] < out[2]
