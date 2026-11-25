import numpy as np

from prism.geometry import radius_of_gyration, residue_centers
from prism.gyration import gyration_decomposition
from prism.projector import MappingSpec


def test_gyration_decomposition_tracks_inside_and_between_beads():
    xyz = np.random.default_rng(8).normal(size=(6, 12, 3))
    mass = np.arange(1, 13)
    residue_ids = np.repeat(np.arange(6), 2)
    centers = residue_centers(xyz, mass, residue_ids)
    mapping = MappingSpec.uniform(np.bincount(residue_ids, weights=mass), 2)
    between, internal = gyration_decomposition(xyz, mass, residue_ids, mapping, centers)
    np.testing.assert_allclose(between + internal, radius_of_gyration(xyz, mass)**2)
    assert np.all(internal > 0)
