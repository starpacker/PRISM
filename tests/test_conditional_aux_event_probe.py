import numpy as np
import pytest

from prism.v3.conditional_aux_event_probe import event_features


def test_retained_layouts_use_one_matched_extra_measurement():
    core = np.array([-.7, -.9, -1.1])
    normal = event_features(("torsion",), (core,), 0)
    longer = event_features(("torsion",), (np.r_[.2, core],), 0)
    added = event_features(("torsion", "distance"), (core, [1.8]), 0)
    assert normal.shape == longer.shape == added.shape
    np.testing.assert_array_equal(normal[:6], longer[:6])
    np.testing.assert_array_equal(normal[:6], added[:6])
    assert not np.array_equal(normal[6:8], longer[6:8])
    assert not np.array_equal(normal[6:8], added[6:8])
    with pytest.raises(ValueError, match="retained"):
        event_features(("torsion", "distance"), (np.r_[.2, core], [1.8]), 0)
