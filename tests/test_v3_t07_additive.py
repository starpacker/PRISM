import numpy as np

from prism.v3.t07_additive import event_probability, partition, fit_compact, rollout_compact


def test_sized_end_and_interior_partitions_are_disjoint():
    for size in range(3, 31):
        ends, interior = partition(size)
        assert len(ends) == len(interior)
        assert 0 < len(ends) < size
        assert not set(ends) & set(interior)


def test_original_quarter_threshold_and_three_step_future_dwell():
    paths = np.array([[[1, 2, 2, 2], [2, 2, 1, 2], [1, 1, 1, 1]]])
    np.testing.assert_allclose(event_probability(paths, 5), [1/3])
    np.testing.assert_allclose(event_probability(paths, 4), [1.])


def test_compact_partition_rollout_keeps_subgroup_and_complement_in_range():
    t = np.arange(120)
    subgroup = np.rint(2 + 1.5*np.sin(t/8)).astype(int)
    total = subgroup + np.rint(3 + 2*np.cos(t/13)).astype(int)
    model = fit_compact([(total, subgroup, 12, 4)], moment="subgroup", dt=1., half=1., width=3)
    noise = np.random.default_rng(21).normal(size=(1, 8, 16, 2))
    q, s = rollout_compact(model, total[None, :3], subgroup[None, :3], 12, 4, noise)
    assert q.shape == (1, 8, 16) and (s <= 4).all()
    assert ((q.astype(int)-s >= 0) & (q.astype(int)-s <= 8)).all()
    expected, _ = rollout_compact(model, total[None, :3], subgroup[None, :3], 12, 4, noise[:, :, :6])
    np.testing.assert_array_equal(q[:, :, :6], expected)
