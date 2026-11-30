import numpy as np

from prism.v2.dynamics import TokenDynamics, generate
from prism.v2.feedback import generate_ablated


def test_ablation_preserves_observed_lags_and_removes_only_generated_edges():
    # x_next = 2*y(older) + 3*y(newer), y_next = x(newer).
    model = TokenDynamics(2, np.zeros(2), np.ones(2),
        np.array([[0,0],[2,0],[0,1],[3,0],[0,0.]]), np.zeros((2,2)))
    initial = np.array([[1.,4.],[2.,5.]])
    baseline = generate(model,initial,3,1,7)
    np.testing.assert_array_equal(generate_ablated(model,initial,3,1,7),baseline)
    actual = generate_ablated(model,initial,3,1,7,[(1,0)])
    np.testing.assert_array_equal(actual[0], [[23,2],[10,23],[0,10]])


def test_uncut_rollout_keeps_stochastic_members_identical():
    rng = np.random.default_rng(53)
    model = TokenDynamics(1,np.array([1.,4.]),np.array([2.,3.]),rng.normal(size=(3,2)),np.eye(2))
    initial = rng.normal(size=(1,2))
    baseline = generate(model,initial,6,5,14)
    np.testing.assert_array_equal(generate_ablated(model,initial,6,5,14),baseline)
    cut = generate_ablated(model,initial,6,5,14,[(0,1)])
    np.testing.assert_array_equal(cut[:,0],baseline[:,0])
