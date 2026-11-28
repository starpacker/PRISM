import numpy as np

from prism.v3.t03_critics import forecast_cdf
from scripts.v3_audit_t03_readout import bridge_controls, shuffle_leads


def test_time_shuffle_preserves_each_marginal_and_breaks_path_identity():
    paths = np.arange(24).reshape(4, 6)
    shuffled = shuffle_leads(paths, seed=7)
    np.testing.assert_array_equal(shuffled[:, 0], paths[:, 0])
    np.testing.assert_array_equal(np.sort(shuffled, axis=0), paths)
    np.testing.assert_array_equal(shuffled, shuffle_leads(paths, seed=7))
    assert not np.array_equal((shuffled // 6), np.broadcast_to(paths[:, :1] // 6, paths.shape))


def test_bridge_ablation_preserves_static_reference_and_first_generated_marginal():
    reference, target = 0., -np.pi / 3
    bridge = dict(coef=np.array([[0., 1.], [3., 0.], [0., 0.], [0., 0.], [0., 0.],
                                 [0., 0.], [0., 0.]]), residual=[0.])
    paths = np.array([[0., 1.4, 1.4], [0.1, 1.4, -1.4]])
    controls = bridge_controls(paths, reference, target, bridge, np.zeros(2, dtype=int), seed=9)
    np.testing.assert_array_equal(controls["frozen_first"][:, 0], controls["original"][:, 0])
    np.testing.assert_allclose(controls["static_reference"], target)
    assert np.all(np.diff(controls["frozen_first"], axis=1) == 0)
    assert np.any(np.diff(controls["original"], axis=1))
    np.testing.assert_array_equal(np.sort(controls["shuffled_leads"], axis=0),
                                  np.sort(controls["original"], axis=0))
    assert not forecast_cdf(controls["static_reference"], basin=0).any()
