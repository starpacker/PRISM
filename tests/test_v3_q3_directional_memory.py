import numpy as np

from prism.v3.q3_directional_memory import fit_directional, initialize, rollout_directional
from prism.v3.q3_partition_memory import fit_partition_memory, rollout


def test_directional_history_uses_separate_upward_and_downward_relaxation():
    values = np.array([[[0.25, 0.0], [0.75, 0.25], [0.25, 0.0]]])
    state = initialize(values, 1.0, [[1.0, 2.0], [2.0, 1.0]])
    slow_alpha = 1.-2.**(-0.5)
    np.testing.assert_allclose(state, [[0.5-0.25*slow_alpha, 0.125*slow_alpha, 0.25, 0.0]])
    assert state.shape == (1, 4) and state.nbytes == 32


def test_symmetric_directional_rollout_preserves_baseline_physical_path():
    total = np.array([4, 5, 6, 6, 5, 4, 3, 3, 4, 5, 6, 7])
    group = np.array([1, 2, 2, 1, 1, 2, 1, 0, 1, 2, 2, 1])
    trace = [(total, group, 8, 2)]
    opts = dict(width=3, dt=.1, recursions=(0, 1))
    reference = fit_partition_memory(trace, half=(.7, .3), **opts)
    reduced = fit_directional(trace, half=((.7, .7), (.3, .3)), **opts)
    noise = np.random.default_rng(45).normal(size=(1, 8, 31, 2))
    inputs = total[None, :3], group[None, :3], 8, 2, noise
    a, b, clips = rollout(reference, *inputs)
    x, y, corrections = rollout_directional(reduced, *inputs)
    np.testing.assert_array_equal(a, x)
    np.testing.assert_array_equal(b, y)
    assert clips == corrections


def test_directional_rollout_enforces_additive_count_capacity():
    total = np.array([4, 5, 6, 6, 5, 4, 3, 3, 4, 5, 6, 7])
    group = np.array([1, 2, 2, 1, 1, 2, 1, 0, 1, 2, 2, 1])
    model = fit_directional([(total, group, 8, 2)], width=3, dt=.1, half=((.7, 1.4), (.3, .7)),
                            recursions=(0, 1))
    extreme = 80*np.random.default_rng(7).normal(size=(1, 8, 31, 2))
    q, g, clips = rollout_directional(model, total[None, :3], group[None, :3], 8, 2, extreme)
    assert clips > 0
    assert np.all(g <= 2)
    assert np.all(q >= g)
    assert np.all(q.astype(int)-g <= 6)
