import numpy as np

from prism.v3.q3_partition_memory import advance, fit_partition_memory, initialize, rollout


def test_two_memory_slots_update_from_their_own_coordinates():
    pairs = np.array([[[.8, -.02], [.75, -.04], [.9, .01]], [[.5, .1], [.65, 0.], [.6, .05]]])
    extra = np.array([[.81, -.05], [.71, .04]])
    before = initialize(pairs, .1, (.3, .7))
    state = advance(before, extra, .1, (.3, .7))
    np.testing.assert_array_equal(state, initialize(np.concatenate((pairs, extra[:, None]), axis=1), .1, (.3, .7)))
    np.testing.assert_array_equal(state[:, 2:], extra)
    assert state.shape == (2, 4)


def test_partition_rollout_has_causal_replay_and_additive_integer_support():
    t = np.arange(141)
    selected = np.rint(4 + 2 * np.sin(t / 11)).astype(int)
    target = selected + np.rint(13 + 4 * np.cos(t / 8)).astype(int)
    model = fit_partition_memory([(target, selected, 27, 8)], width=21, dt=.1, half=(.3, .7))
    q, group = target[:21][None], selected[:21][None]
    noise = np.random.default_rng(77).normal(size=(1, 5, 27, 2)) * 7
    total, sub, clipped = rollout(model, q, group, 27, 8, noise)
    rest = total.astype(int) - sub
    assert np.all(sub <= 8) and np.all((0 <= rest) & (rest <= 19))
    assert clipped > 0
    short_total, short_sub, _ = rollout(model, q, group, 27, 8, noise[:, :, :8])
    np.testing.assert_array_equal(short_total, total[:, :, :8])
    np.testing.assert_array_equal(short_sub, sub[:, :, :8])
