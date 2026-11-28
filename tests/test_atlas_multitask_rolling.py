from dataclasses import replace

import numpy as np
import pytest

from prism.v2.dynamics import TokenDynamics
from prism.v2.streaming_memory import StreamingMemory
from prism.v2.volatility_memory import VolatilityMemory
from scripts import v2_benchmark_atlas_multitask_rolling as rolling


def scalar(mean, scale, coef, sigma):
    transition = TokenDynamics(2, np.array([mean]), np.array([scale]), np.array(coef)[:, None],
                               np.array([[sigma]]), ridge=.01)
    return StreamingMemory(transition, observed_frames=5, decay=.85)


def test_rebased_scalar_preserves_generated_physical_path_and_rolling_power():
    source = scalar(-.4, .55, [.35, .63, -.061], .4)
    coordinates = scalar(.2, 2.6, [.25, .65, .1], .21)
    mapped = rolling.rebase_scalar(source, coordinates)
    generator = np.random.default_rng(421)
    legal = generator.normal(size=(3, 5, 1))
    draws = generator.normal(size=(3, 16, 12, 1))
    np.testing.assert_allclose(source.generate_batch(legal, draws), mapped.generate_batch(legal, draws), atol=2e-13)
    power = VolatilityMemory(source, (.1, .25), .03, True)
    np.testing.assert_allclose(power.generate_batch(legal, draws), power.transfer_to(mapped).generate_batch(legal, draws),
                               atol=2e-13)
    with pytest.raises(ValueError, match="history and decay"):
        rolling.rebase_scalar(source, replace(coordinates, observed_frames=8))
