import numpy as np

from prism.v2.operators import Structure
from scripts.v2_p2_atlas import crps, programs


def test_crps_matches_pairwise_formula():
    paths = np.array([[0., 3.], [2., 4.], [5., 6.]])
    truth = np.array([1., 7.])
    expected = np.abs(paths - truth).mean(axis=0) - 0.5 * np.abs(
        paths[:, None] - paths[None, :]).mean(axis=(0, 1))
    np.testing.assert_allclose(crps(paths, truth), expected)


def test_mapping_uses_residue_identity_not_chain_sort_order():
    residues = np.arange(0, 120, 2)
    # Topology order differs from the positional selector's chain sort order.
    a = np.arange(len(residues))
    xyz = np.zeros((2, len(residues), 3))
    xyz[:, :, 0] = a
    structure = Structure(xyz_nm=xyz, mass=np.ones(len(a)), residue_index=residues,
                          residue_name=np.repeat('ALA', len(a)), atom_name=np.repeat('CA', len(a)),
                          chain_id=np.where(a < 30, 'B', 'A'), element=np.repeat('C', len(a)))
    spec, columns, meta = programs(residues, [[[1, 5], [4, 5]], [[2, 5], [3, 5]]], 71)
    projected = spec.project(structure)
    for arm, ix in columns.items():
        pairs = meta[f'{arm[0]}:{arm[1]}']['pairs_in_ca_order']
        expected = np.array([j - i for i, j in pairs])
        np.testing.assert_allclose(projected[:, ix], np.stack([expected, expected]))
    assert meta['fixed_shared:-1']['d'] == meta['random_shared:-1']['d'] == 6
    assert not set(meta['fixed_shared:-1']['pairs_in_ca_order'][2:]) & set(
        meta['random_shared:-1']['pairs_in_ca_order'][2:])
