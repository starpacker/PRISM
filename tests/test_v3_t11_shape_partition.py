import numpy as np

from prism.v3 import t11_shape_partition as shape


def test_mass_partition_is_exact_additive_and_rigid_invariant():
    rng = np.random.default_rng(17)
    xyz = rng.normal(size=(8, 9, 3))
    weights = np.arange(1., 10.)
    mask = np.arange(len(weights)) < 4
    within, between = shape.components(xyz, weights, mask)
    center = np.average(xyz, axis=1, weights=weights)
    total = np.average(np.square(xyz - center[:, None]).sum(axis=-1), axis=1, weights=weights)
    np.testing.assert_allclose(within + between, total)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    np.testing.assert_allclose(shape.components(xyz @ rotation + 32., weights, mask), (within, between))
    np.testing.assert_allclose(shape.components(xyz[:, ::-1], weights[::-1], mask[::-1]), (within, between))


def test_static_region_binding_keeps_residues_together_and_matches_counts():
    centers = np.column_stack((np.linspace(-10., 10., 15), np.sin(np.arange(15)), np.zeros(15)))
    mass = np.repeat([12., 16., 12.], len(centers))
    residues = np.tile(np.arange(len(centers)), 3)
    xyz = centers[residues]
    masks = shape.bind(xyz, mass, residues)
    for mask in masks.values():
        for ix in np.unique(residues):
            assert np.unique(mask[residues == ix]).size == 1
    assert masks["geometry"].sum() == masks["shift"].sum()
    assert not np.array_equal(masks["geometry"], masks["shift"])
    assert not np.array_equal(masks["geometry"], ~masks["shift"])
