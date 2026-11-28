import numpy as np
from scripts.v2_benchmark_atlas_second_add import RaggedVAR, decide


def test_joint_discovers_pair_hidden_by_first_stop():
    singles = {"target_long": 0., "bend_2": -.1, "contact_2": -.2, "span_2": -.3}
    assert decide(singles, {"bend+contact": .3}) == ("target_long", "bend+contact")
    assert decide(singles, {}) == ("target_long", "target_long")


def test_ragged_rollout_moves_only_target_lag_and_updates_both_auxiliaries():
    model = RaggedVAR(1, np.zeros(4), np.ones(4), np.zeros(3), np.ones(3),
                      np.vstack((np.eye(3, k=0), np.zeros((2, 3)))), np.zeros((3,3)))
    state=np.array([[7.,10.,11.,12.]])
    y=model.generate(state, np.zeros((1,1,2,3)))
    np.testing.assert_equal(y[0,0], [[7.,10.,11.],[10.,7.,10.]])
    assert state.tolist()==[[7.,10.,11.,12.]]
