import numpy as np
import pytest

from prism.dynamics import shuffled_past
from prism.projector import MappingSpec
from scripts.run_e0 import geometry_readout
from prism.tasks import TaskSpec


@pytest.mark.parametrize("pair", [(0, 7), (1, 8), (6, 7)])
def test_required_singletons_preserve_q2_geometry(pair):
    x = np.random.default_rng(4).normal(size=(8, 9, 3))
    for k in (5, 7, 9):
        m = MappingSpec.with_singletons(np.arange(1, 10), k, pair)
        assert m.K == k and all((i,) in m.membership for i in pair)
        q = TaskSpec("Q2", "pair_distance", (pair,), 1.0, .8)
        np.testing.assert_allclose(geometry_readout(q, m.apply(x), m),
                                   np.linalg.norm(x[:, pair[0]] - x[:, pair[1]], axis=1))


def test_singletons_validate_budget():
    with pytest.raises(ValueError, match="required"):
        MappingSpec.with_singletons(np.ones(10), 2, (2, 8))


def test_shuffling_is_per_window_and_preserves_anchor_and_contents():
    x = np.arange(40).reshape(5, 8, 1)
    y = shuffled_past(x, np.random.default_rng(20))
    np.testing.assert_array_equal(x[:, -1], y[:, -1])
    np.testing.assert_array_equal(x, np.sort(y, axis=1))
    assert (x[:, :-1] != y[:, :-1]).any()


def test_pooled_history_is_insensitive_to_past_order():
    from prism.dynamics import LinearDynamics

    rng = np.random.default_rng(7)
    xyz = rng.normal(size=(30, 3, 3))
    model = LinearDynamics.fit([xyz], 8, pool_past=True)
    a = model.step(xyz[:8][None], np.random.default_rng(3))
    b = model.step(xyz[[6, 3, 2, 0, 1, 5, 4, 7]][None], np.random.default_rng(3))
    np.testing.assert_allclose(a, b, atol=1e-13)


def test_partial_correlation_removes_endpoint_history():
    from prism.context import partial_scores

    rng = np.random.default_rng(341)
    control, signal = rng.normal(size=(2, 512))
    y = 4 * control + signal
    nuisance = control + rng.normal(size=len(y)) * .1
    scores = partial_scores(control[:, None], np.column_stack((nuisance, signal)), y)
    assert scores[1] > .98 and scores[0] < .15


def test_exponential_memory_is_causal_and_fixed_size():
    from prism.memory import ExponentialMemory

    r = np.random.default_rng(2)
    path = r.normal(size=(40, 3, 3))
    model = ExponentialMemory.fit([path], 8, .6, 0.001, np.ones(3))
    a = model.generate(path[:8], 4, 2, 3)
    b = model.generate(path[:8], 7, 2, 3)
    np.testing.assert_allclose(a, b[:, :4])
    assert model.cached_scalars == 18
    with pytest.raises(ValueError, match="exactly"):
        model.generate(path[:9], 4, 2, 3)


def test_context_gate_rejects_constant_features_and_keeps_repeated_signal():
    from prism.context_gate import choose_context

    rng = np.random.default_rng(967)
    replicas = []
    for _ in range(2):
        control, signal = rng.normal(size=(2, 200))
        f = np.zeros((200, 4, 2))
        f[:, 2, 0] = signal
        replicas.append((control[:, None], f, 2 * control + 2 * signal))
    options = (np.arange(4), np.arange(4), 1, (.5, 1.), .1, .02)
    selected, *_ = choose_context(replicas, *options)
    assert selected[0] == "residual"
    flat = [(x, np.zeros_like(f), y) for x, f, y in replicas]
    selected, *_ = choose_context(flat, *options)
    assert selected == ("core", 0.)
