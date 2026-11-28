from types import SimpleNamespace

import numpy as np

from scripts import v2_benchmark_atlas_context as trial


def test_selector_prior_assigns_equal_weight_to_each_level_in_the_hierarchy():
    records = []
    for family, cluster, n, k, x in (("T02", "a", 4, 2, 1.), ("T02", "a", 1, 5, 0.),
                                      ("T02", "b", 1, 3, 4.), ("T04", "c", 7, 1, 10.)):
        features = np.full((n, k, 1), x)
        gains = np.ones((n, k))
        case = SimpleNamespace(metadata={"cluster": cluster})
        q = SimpleNamespace(family=family, kind=family, candidates=[SimpleNamespace(name=str(i)) for i in range(k)])
        records.append((case, q, [], features, features, gains))
    fitted, _, _ = trial.fit_utility(records, equal_family=True)
    expected = (((4*1. + 0.)/5 + 4.)/2 + 10.)/2
    np.testing.assert_allclose(fitted["learned"].mean, [expected])
