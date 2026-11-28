import numpy as np

from prism.tasks import TaskSpec, observe as reference_observe
from prism.v3.q3_contact_network import bounded_gaussian_crps, contact_context, contact_values, gaussian_crps


def test_task_projection_keeps_registered_matched_pairs_and_strict_cutoff():
    centers = np.array([[[0., 0., 0.], [.8, 0., 0.], [.1, 0., 0.]],
                        [[0., 0., 0.], [.79, 0., 0.], [.1, 0., 0.]]])
    task = TaskSpec("Q3.0", "contact_fraction", ((0, 1),), 5., .8)
    actual = contact_values(centers, task.pairs, cutoff=.8, operator="hard")
    np.testing.assert_array_equal(actual, [0., 1.])
    np.testing.assert_array_equal(actual, reference_observe(task, None, None, centers))


def test_cross_region_context_matches_cardinality_and_excludes_target_edges():
    points = np.c_[np.tile(np.arange(6) * .23, 2), np.repeat([0., .41], 6), np.zeros(12)]
    query = ((0, 6), (1, 6), (2, 6), (3, 7))
    bank = contact_context(points, query, side=0, cutoff=.8, separation=4, max_edges=4)
    assert "native_margin" in bank
    for item in bank.values():
        assert len(item.actual) == len(item.swap)
        assert not set(item.swap) & set(query)
        assert all(i + j < len(points) - 1 for i, j in item.actual)
        assert all(i + j >= len(points) - 1 for i, j in item.swap)
    if "extra_margin" in bank:
        assert not set(bank["extra_margin"].actual) & set(query)


def test_gaussian_crps_uses_scale_and_agrees_with_loc_scale_identity():
    centro = gaussian_crps([0., 0.], [1., 2.], [0., 0.])
    np.testing.assert_allclose(centro, (np.sqrt(2.) - 1.) / np.sqrt(np.pi) * np.array([1., 2.]))
    assert gaussian_crps([0.], [1.], [2.])[0] > centro[0]


def test_bounded_score_matches_crps_integrated_only_over_physical_support():
    from scipy.integrate import quad
    from scipy.special import ndtr

    mean, sigma, y = .96, .18, .94
    expected = quad(lambda x: (ndtr((x-mean)/sigma)-(x>=y))**2, 0, 1, points=[y])[0]
    np.testing.assert_allclose(bounded_gaussian_crps(mean, sigma, y), expected)
