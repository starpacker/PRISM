import numpy as np

from prism.geometry import residue_centers, radius_of_gyration, whole_coordinates
from prism.splits import groups, assign_splits, purged_ranges
from prism.tasks import reference_tasks


def test_periodic_bond_uses_minimum_image():
    xyz = np.array([[[0.95, 0, 0], [0.05, 0, 0], [0.15, 0, 0]]])
    repaired = whole_coordinates(xyz, np.eye(3)[None], np.array([[0, 1], [1, 2]]))
    np.testing.assert_allclose(repaired[0, :, 0], [0.95, 1.05, 1.15])


def test_mass_weighted_tasks_are_rigid_transform_invariant():
    xyz = np.array([[0., 0, 0], [1, 0, 0], [2, 0, 0]])
    masses, residues = np.array([1, 3, 2]), np.array([0, 0, 1])
    com = residue_centers(xyz, masses, residues)
    np.testing.assert_allclose(com[:, 0], [.75, 2])
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    np.testing.assert_allclose(radius_of_gyration(xyz, masses), radius_of_gyration(xyz @ rotation + 7, masses))


def test_reference_tasks_include_two_queries_per_local_operator():
    centers = np.column_stack([np.linspace(0, .3, 12), np.zeros((12, 2))])
    tasks = reference_tasks(centers, 1.0, 0.8, 4)
    counts = {operator: sum(t.operator == operator for t in tasks)
              for operator in ("radius_of_gyration", "pair_distance", "contact_fraction")}
    assert counts == {"radius_of_gyration": 1, "pair_distance": 2, "contact_fraction": 2}
    assert all(j - i >= 4 for task in tasks for i, j in task.pairs)


def test_cross_dataset_same_pdb_and_close_sequences_share_group():
    seq = "ACDEFGHIKLMNPQRSTVWY"
    items = [("ATLAS", "1abc_A", seq), ("mdCATH", "1abcA01", "WWWWWW"),
             ("mdCATH", "2xyzA00", seq[:-1] + "F"), ("ATLAS", "3zzz_B", "AAAAAAA"), ("ATLAS", "4zzz_A", "CCCCCCC")]
    clustering = groups(items, 0.30, 0.75)
    assert len({clustering[(d, i)] for d, i, _ in items[:3]}) == 1
    assert clustering[items[3][:2]] != clustering[items[0][:2]]
    split = assign_splits(clustering, 42)
    assert split[items[0][:2]] == split[items[2][:2]]


def test_window_purge_is_at_least_history_plus_horizon():
    fit, select = purged_ranges(1001, 16, 100)
    assert select[0] - fit[1] >= 116
    assert fit[1] - fit[0] >= 116 and select[1] - select[0] >= 116
