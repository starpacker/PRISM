import numpy as np

from scripts import v2_fit_atlas_cluster_scaling as fit
from scripts import v2_register_atlas_cluster_scaling as registration


def test_equal_total_and_equal_cluster_exposures_use_nested_one_step_identities():
    for group in registration.GROUPS:
        previous_starts = None
        for n in registration.SIZES:
            total = registration.budget(n,group,"equal_total")
            per = registration.budget(n,group,"equal_cluster")
            assert n*total == 30*per
            starts, query, _ = fit.subset_schedule("protein",group,1001,4,total)
            all_starts, all_query, _ = fit.subset_schedule("protein",group,1001,4,per)
            np.testing.assert_array_equal(starts,all_starts[:total])
            np.testing.assert_array_equal(query,all_query[:total])
            assert len(set(starts)) == total and np.all(starts%5 == 0) and max(starts)+21 < 1001
            if previous_starts is not None:
                assert set(starts) < previous_starts
            previous_starts = set(starts)
