import numpy as np

from prism.v3.t16_dual_critics import fit_kernel, onset_loss, re_pair, rollout


def test_t16_trajectory_kernel_replays_and_preserves_physical_counts():
    rng = np.random.default_rng(163)
    q = np.clip(.85 + .02 * rng.normal(size=60), 0, 1)
    z = np.column_stack((q, 1.02 + .01 * rng.normal(size=len(q)), .1 + .03 * rng.normal(size=len(q))))
    meta = np.array([np.log(17), np.log(10), 1.4])
    model = fit_kernel([(z, meta)], conditioned=True)
    noise = rng.standard_normal((1, 5, 10, 3))
    inputs = model, z[None, :3], meta[None], [2], [[17, 10]], noise
    paths = rollout(*inputs, scale=1.)
    assert np.array_equal(paths, rollout(*inputs, scale=1.))
    for column, capacity in ((0, 17), (2, 10)):
        count = paths[..., column] * capacity
        assert np.allclose(count, np.rint(count))
        assert np.all((count >= 0) & (count <= capacity))
    assert np.all(paths[..., 1] > 0)


def test_repair_preserves_every_full_marginal_path():
    draws = np.arange(75).reshape(5, 5, 3)
    result = re_pair(draws[None], np.random.default_rng(161))[0]
    assert np.array_equal(result[..., 0], draws[..., 0])
    for variable in (1, 2):
        assert sorted(map(tuple, result[..., variable])) == sorted(map(tuple, draws[..., variable]))
    assert not np.array_equal(result, draws)


def test_cdf_loss_uses_known_onsets_and_observable_censored_leads():
    assert onset_loss([0., 0., 1., 1.], None, 2) == 0.
    assert onset_loss([0., 1., 1., 1.], 2, 2) == 0.
    assert onset_loss([1., 1., 1., 1.], 2, 2) == .25
