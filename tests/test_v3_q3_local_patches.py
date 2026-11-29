import numpy as np

from prism.v3.q3_local_patches import candidate_bank, incremental_scores
from prism.v3.q3_proposer import candidate_bank as original_bank


def test_local_patches_are_replayable_and_keep_the_original_controls():
    rng = np.random.default_rng(61)
    static = rng.uniform(0., 1., size=(12, 3))
    observed = static + rng.normal(0., .08, (21, *static.shape))
    edges = np.column_stack(np.triu_indices(len(static), k=1))
    old, _ = original_bank(static, observed, edges, .8)
    new, details = candidate_bank(static, observed, edges, .8)
    assert new["boundary"] == old["boundary"]
    assert new["toggling"] == old["toggling"]
    assert new == candidate_bank(static, observed, edges, .8)[0]
    assert all(len(x) == len(set(x)) == len(edges) // 4 for x in new.values())
    assert not set(new["local_predictive"]) & set(new["local_swap"])
    assert details["patches"] <= len(static)
    assert details["anchors"]["local_predictive"] in edges


def test_forward_split_scores_an_increment_beyond_target_history():
    rng = np.random.default_rng(1)
    signal = rng.normal(size=20)
    unrelated = rng.normal(size=20)
    total = np.r_[0., 0., np.cumsum(signal[:-1])]
    patches = np.column_stack((np.r_[0., np.cumsum(signal)], np.r_[0., np.cumsum(unrelated)], total))
    scores = incremental_scores(total, patches)
    assert scores[0] > scores[1]
    assert scores[0] > 0.
    assert abs(scores[2]) < 1e-12


def test_constant_prefix_produces_finite_safe_patch_scores():
    series = np.ones(21)
    patches = np.ones((21, 2))
    np.testing.assert_array_equal(incremental_scores(series, patches), np.zeros(2))
