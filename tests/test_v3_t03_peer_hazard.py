import numpy as np

from prism.v3 import t03_peer_hazard as residual


def test_peer_correction_uses_real_signal_and_preserves_zero_state():
    x = np.r_[np.ones(200), -np.ones(200)][:, None]
    p = np.full(len(x), .4)
    model = residual.fit_offset(x, p, x[:, 0] > 0., np.ones(len(x)), penalty=.01)
    result = residual.apply_offset(x, p, model)
    assert result[:200].min() > .8
    assert result[200:].max() < .2
    np.testing.assert_array_equal(residual.apply_offset(np.zeros_like(x), p, model), p)
