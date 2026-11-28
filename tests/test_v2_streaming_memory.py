import numpy as np
import pytest

from prism.memory import discounted_past
from prism.v2.dynamics import make_windows


def test_compact_memory_recovers_state_and_rolls_from_generated_values():
    from prism.v2.streaming_memory import StreamingMemory

    rng = np.random.default_rng(17)
    series = [np.cumsum(rng.normal(size=(75, 2)), axis=0) for _ in range(5)]
    items = [make_windows(x, 8) for x in series]
    x, y = (np.concatenate([item[i] for item in items]) for i in (0, 1))
    model = StreamingMemory.fit(x, y, half_life_ns=1.5, stride_ns=0.5)
    initial = x[50]
    unrolled = model.generate(initial, steps=3, samples=7, seed=15)

    draws = np.random.default_rng(15)
    mean = discounted_past(initial, model.decay)[-1]
    state = np.broadcast_to(np.stack((mean, initial[-1])), (7, 2, 2)).copy()
    first = model.transition.step(state, draws)
    state[:, 0] = model.decay * state[:, 0] + (1 - model.decay) * state[:, 1]
    state[:, 1] = first
    second = model.transition.step(state, draws)
    np.testing.assert_allclose(unrolled[:, 0], first)
    np.testing.assert_allclose(unrolled[:, 1], second)
    assert model.cached_scalars == 4
    with pytest.raises(ValueError, match="history"):
        model.generate(initial[1:], steps=3, samples=7, seed=15)


def test_compact_memory_rejects_invalid_times():
    from prism.v2.streaming_memory import StreamingMemory

    x, y = make_windows(np.ones((10, 1)), 2)
    with pytest.raises(ValueError, match="time"):
        StreamingMemory.fit(x, y, half_life_ns=0, stride_ns=1)
