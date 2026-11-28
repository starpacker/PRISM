from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v2_benchmark_atlas_t02_physical as physical


def test_signed_order_and_radian_periodicity_are_preserved():
    x = np.array([0., np.pi - 1e-9, -np.pi + 1e-9])
    np.testing.assert_allclose(physical.circular_discrepancy(x, x + 2*np.pi), 0., atol=2e-15)
    assert physical.circular_discrepancy(x, x+.4) == pytest.approx(.4)


def test_continuous_physical_paths_are_generated_from_exact_legal_history():
    from prism.v2.dynamics import TokenDynamics
    from scripts import v2_benchmark_atlas_controls as controls
    model = TokenDynamics(3, np.zeros(2), np.ones(2), np.zeros((7, 2)), np.eye(2), controls.RIDGE)
    task = SimpleNamespace(horizon_frames=4, protocol=SimpleNamespace(history_frames=3))
    obs = np.zeros((1, 3))
    rowkey = [("system", "cluster", 2, "dev", "q", 4)]
    paths = physical.rollout(task, rowkey, obs, model, 52, noise_dimensions=2)
    assert paths.shape == (1, controls.ROLLOUT_SAMPLES, 4)
    with pytest.raises(ValueError, match="legal history"):
        physical.rollout(task, rowkey, np.zeros((1, 4)), model, 52, noise_dimensions=2)
