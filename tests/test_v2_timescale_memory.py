import numpy as np

from prism.v2.dynamics import TokenDynamics, generate, make_windows
from prism.v2.streaming_memory import StreamingMemory


def test_lag_rollout_batch_matches_seeded_legacy_generation():
    from prism.v2.dynamics import generate_batch

    data = np.random.default_rng(5).normal(size=(90, 2))
    x, y = make_windows(data, 4)
    model = TokenDynamics.fit(x, y)
    innovations = np.random.default_rng(17).normal(size=(11, 6, 2)).transpose(1, 0, 2)
    result = generate_batch(model, x[:2], np.stack((innovations, innovations)))
    np.testing.assert_allclose(result, np.stack([generate(model, h, 11, 6, 17) for h in x[:2]]))


def test_two_timescales_keep_the_previous_frame_and_an_exponential_summary():
    from prism.v2.streaming_memory import MultiTimescaleMemory

    # For decay 0.5, the past summary at frame 3 is (1/4)*1+(1/4)*3+(1/2)*5.
    # Two draws with zero noise disclose the exact recursive update.
    transition = TokenDynamics(3, np.zeros(1), np.ones(1),
                               np.array([[0.0], [1.0], [0.0], [0.0]]), np.zeros((1, 1)))
    model = MultiTimescaleMemory(transition, 4, (0.0, 0.5))
    paths = model.generate_batch(np.array([[[1.0], [3.0], [5.0], [7.0]]]), np.zeros((1, 2, 2, 1)))
    assert model.cached_scalars == 3
    np.testing.assert_allclose(paths[0, :, :, 0], [[3.5, 5.25], [3.5, 5.25]])


def test_one_timescale_fit_preserves_the_existing_stream():
    from prism.v2.streaming_memory import MultiTimescaleMemory

    x, y = make_windows(np.random.default_rng(12).normal(size=(80, 1)), 7)
    single = StreamingMemory.fit(x, y, half_life_ns=0.6, stride_ns=0.1)
    common = MultiTimescaleMemory.fit(x, y, half_lives_ns=(0.6,), stride_ns=0.1)
    noise = np.random.default_rng(10).normal(size=(3, 8, 12, 1))
    assert common.cached_scalars == single.cached_scalars == 2
    np.testing.assert_allclose(common.generate_batch(x[:3], noise), single.generate_batch(x[:3], noise))
