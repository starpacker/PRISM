import numpy as np

from prism.v3 import q3_packed_bundle as packed


def test_each_packed_layout_uses_the_same_32_bytes_and_exact_current_counts():
    total = np.array([[4, 6, 5, 7, 8]])
    groups = np.array([[[1, 2], [2, 2], [2, 1], [3, 2], [3, 3]]])
    for number in range(3):
        capacities = [3] * number
        count, moments = packed.initialize(total, groups[..., :number], 12, capacities, .1, [.7, .3, 1.4])
        assert count.dtype == np.uint16
        assert moments.dtype == np.float64
        assert count[0].nbytes + moments[0].nbytes == 32
        np.testing.assert_array_equal(count[0, :4-number], total[0, ::-1][:4-number])
        np.testing.assert_array_equal(count[0, 4-number:], groups[0, -1, :number])


def test_two_group_integer_projection_meets_all_three_capacities():
    total = np.array([0, 1, 4, 9, 10])
    proposal = np.array([[-2, -3], [3, 3], [7, 4], [-7, 2], [-7, 11]])
    got = packed.project_groups(total, proposal, 10, [3, 4])
    for c, y, x in zip(total, proposal, got, strict=True):
        feasible = [(a, b) for a in range(4) for b in range(5) if 0 <= c - a - b <= 3]
        loss = min(np.square(y - a).sum() for a in feasible)
        assert tuple(x) in feasible
        assert np.square(y - x).sum() == loss


def test_bundle_uses_disjoint_named_edges_and_deterministic_swap():
    edge = np.array([-.4, .25, -.2, .1, .05, .09, -.11, .2])
    activity = np.array([.8, .7, .4, .95, .6, .56, .58, .49])
    roles = packed.bind_bundle([4, 5], edge, activity)
    assert roles["second"] == [0, 3]
    assert not set([4, 5]) & set(roles["second"])
    assert not set(roles["swap"]) & set([4, 5, *roles["second"]])
    np.testing.assert_equal(roles, packed.bind_bundle([4, 5], edge, activity))


def test_fitted_rollouts_keep_exact_additive_counts_for_all_layouts():
    rng = np.random.default_rng(123)
    pieces = rng.binomial([3, 4, 5], .5, size=(250, 3))
    total = pieces.sum(axis=1)
    for number in range(3):
        capacities = [3, 4][:number]
        groups = pieces[:, :number]
        model = packed.fit([(total, groups, 12, capacities)], width=21, dt=.1, half=[.7, .3, 1.4],
                           noise_scale=.5, ridge=.001, pooling=32, recursions=(0, 1))
        noise = rng.normal(size=(1, 3, 50, number + 1))
        paths, _ = packed.rollout(model, total[None, :21], groups[None, :21], 12, capacities, noise)
        packed.validate(paths[..., 0], paths[..., 1:], 12, np.asarray(capacities))
        assert paths.dtype == np.uint16
        assert paths.shape == noise.shape
        assert model["state_bytes"] == 32
