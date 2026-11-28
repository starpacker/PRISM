import numpy as np

from prism.v3.physical_moment_memory import init_moments
from prism.v3.q3_free_dynamics import fit_contact_kernel, forecast_contact, retained_state, advance_state


def test_moment_state_has_three_scalars_and_updates_on_generated_value():
    history = np.array([[.8, .7, .9], [.75, .7, .8]])
    state = retained_state(history, "moments3", .1, (.3, .7))
    new = np.array([.85, .6])
    following = advance_state(state, new, "moments3", .1, (.3, .7))
    reference = init_moments(np.column_stack((history,new)), .1, (.3, .7))
    assert following.shape == (2,3)
    np.testing.assert_array_equal(following[:,:2], reference[:,:2])
    np.testing.assert_array_equal(following[:,-1], new)


def test_closed_loop_samples_stay_on_contact_support():
    n = 19
    series = np.tile(np.rint(n*(.7+.15*np.sin(np.arange(110)/5))),2)/n
    model = fit_contact_kernel([(series,n)], "moments3", width=21, dt_ns=.1, half_lives=(.3,.7))
    initial = series[:21][None,:]
    innovation = np.random.default_rng(72).normal(size=(1,8,50))
    paths = forecast_contact(model, initial, n, innovation, state_noise=True)
    assert paths.shape == innovation.shape
    assert paths.dtype == np.uint16
    assert np.all(paths <= n)
    np.testing.assert_array_equal(paths[..., :12],
                                  forecast_contact(model, initial, n, innovation[..., :12], state_noise=True))
