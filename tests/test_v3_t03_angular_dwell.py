import numpy as np

from prism.v3.angular_dwell import initialize, update, transition_probabilities


def test_dwell_and_activity_are_causal_and_wrap_on_the_circle():
    rad=np.deg2rad([[179.,-179.,178.]])
    state=initialize(rad,age_cap=21,decay=.8)
    next_=np.deg2rad([-178.])
    new=update(state,next_,age_cap=21,decay=.8)
    ref=initialize(np.column_stack((rad,next_)),age_cap=21,decay=.8)
    assert state.shape==(1,3) and state.nbytes==24
    assert state[0,1]==3
    np.testing.assert_array_equal(new,ref)
    assert 0.<new[0,2]<.07
    switched=update(new,np.deg2rad([60.]),age_cap=21,decay=.8)
    assert switched[0,1]==1


def test_probability_factorization_keeps_dwell_mass_out_of_destinations():
    stay=np.array([0,2])
    probability=transition_probabilities(stay,np.array([.2,.8]),
        np.array([[.7,.1,.1,.1],[.1,.05,.8,.05]]))
    np.testing.assert_allclose(probability[range(2),stay],[.8,.2])
    np.testing.assert_allclose(probability.sum(1),1.)
    np.testing.assert_allclose(probability[0,1:],.2/3)
