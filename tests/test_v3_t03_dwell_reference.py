import numpy as np

from prism.v3.t03_dwell_reference import cdf_from_hazards, discrete_at_risk, observation_features


def test_discrete_hazard_retains_event_lead_and_excludes_postevent_rows():
    x, y = discrete_at_risk([[.2], [.4]], [2, 4], last_identifiable=3)
    np.testing.assert_allclose(x, [[.2, 1], [.2, 2], [.4, 1], [.4, 2], [.4, 3]])
    np.testing.assert_array_equal(y, [False, True, False, False, False])
    np.testing.assert_allclose(cdf_from_hazards([[.2, .5, .25]]), [[.2, .6, .7]])


def test_matched_probe_carries_the_dwell_censor_marker_without_true_age():
    x = observation_features([[1., 1., 1.], [-1., 1., 1.]], static=[[.2], [.2]],
                             target_reference=[1., 1.], basin=[0, 0], age_cap=21, decay=.8)
    np.testing.assert_allclose(x["state"][:, -3:], [[np.log(4.), 1., 0.], [np.log(3.), 0., .32]])
    np.testing.assert_array_equal(x["static"][0], x["static"][1])
    np.testing.assert_array_equal(x["H3"], x["H21"])
