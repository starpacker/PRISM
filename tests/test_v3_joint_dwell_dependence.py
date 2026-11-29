import numpy as np

from prism.v3 import joint_dwell_dependence as pair


def test_departure_odds_preserve_both_margins_and_are_symmetric():
    p = np.array([0., 1., .88, .62, .015, .3])
    q = np.array([.3, .7, .92, .04, .008, .6])
    odds = np.array([4., -4., -4., 3., 4., 0.])
    joint = pair.probabilities(p,q,odds)
    np.testing.assert_allclose(joint[...,1]+joint[...,3],p,atol=1e-15)
    np.testing.assert_allclose(joint[...,2]+joint[...,3],q,atol=1e-15)
    np.testing.assert_allclose(joint.sum(axis=-1),1.)
    np.testing.assert_allclose(joint,pair.probabilities(q,p,odds)[...,[0,2,1,3]],atol=1e-15)
    assert (joint>=0.).all()
    hi = pair.probabilities(.4,.6,2.)[-1]
    lo = pair.probabilities(.4,.6,-2.)[-1]
    assert lo<.24<hi
    np.testing.assert_allclose(np.log(hi*(1.-.4-.6+hi)/((.4-hi)*(.6-hi))),2.)


def test_zero_strength_replays_independent_signed_dwell():
    from prism.v3 import angular_censor
    from tests.test_v3_t03_dwell_feedback import constant_kernel

    model = constant_kernel()
    history = np.array([[[-1., -1.4, -1.2], [2., 1.9, 2.1]]])
    static = np.zeros((1,2,2))
    families = np.zeros((1,2),dtype=int)
    draws = np.random.default_rng(11).random((1,4,12,2,3))
    pair_path = pair.rollout(model,None,"state",history,static,families,np.array([[.8,11]]),
                            draws,strength=0.)
    for site in range(2):
        expected = angular_censor.sample_paths(model,history[:,site],static[:,site],families[:,site],
                                               draws[:,:,:,site,:])
        np.testing.assert_array_equal(pair_path[:,site],expected)
