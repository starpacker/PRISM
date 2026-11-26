import numpy as np

from prism.dynamics import generate
from prism.rollout_fit import deterministic_rollout
from prism.shared import CoarseGraph, SharedTransition


def test_training_rollout_matches_noise_free_runtime():
    rng = np.random.default_rng(7)
    xyz = rng.normal(size=(8, 6, 3))
    mass = np.arange(1., 7.)
    graph = CoarseGraph.build(xyz[0], mass)
    weights = rng.normal(scale=.01, size=7)
    expected = generate(SharedTransition(graph, 8, .1, weights, 0.), xyz, 5, 1, 2)
    np.testing.assert_allclose(deterministic_rollout(weights, graph, .1, xyz[None], 5), expected)
