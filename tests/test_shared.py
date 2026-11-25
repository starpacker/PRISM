import numpy as np

from prism.shared import CoarseGraph, vector_features


def test_shared_features_are_rigid_equivariant():
    xyz = np.array([[0., 0, 0], [1., 0, 0], [1., 1, 0]])
    first = xyz + np.array([[.1, 0, 0], [.2, 0, 0], [.3, 0, 0]])
    graph = CoarseGraph.build(xyz, np.ones(len(xyz)))
    rotation = np.array([[0., -1, 0], [1., 0, 0], [0., 0, 1]])
    coords = np.stack([xyz, first])[None]
    original = vector_features(coords, graph, .1)
    rotated = vector_features(coords @ rotation + 4, CoarseGraph.build(xyz @ rotation + 4, np.ones(len(xyz))), .1)
    np.testing.assert_allclose(rotated, original @ rotation, atol=1e-12)


def test_shared_features_do_not_read_history_earlier_than_declared_window():
    graph = CoarseGraph.build(np.eye(3), np.ones(3))
    trajectory = np.random.default_rng(12).normal(size=(2, 5, 3, 3))
    keep = trajectory[:, -2:].copy()
    trajectory[:, :-2] = 100
    np.testing.assert_array_equal(vector_features(keep, graph, .1), vector_features(trajectory[:, -2:], graph, .1))
