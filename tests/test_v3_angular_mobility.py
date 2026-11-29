import numpy as np
import pytest

from prism.v3 import angular_censor, angular_mobility


SETTINGS = {"age_cap": 21, "decay": .85}


def test_fixed_ema_initializes_identically_and_survives_a_departure():
    prefix = np.array([[1., 1.05, 1.1], [-1., -.8, -.9]])
    original = angular_censor.initialize(prefix, signed=True, **SETTINGS)
    state = angular_mobility.initialize(prefix, mode="ema", **SETTINGS)
    np.testing.assert_array_equal(state, original)
    assert state[0].nbytes == 24

    end = np.array([-1., 1.])
    fixed = angular_mobility.advance(state, end, mode="ema", **SETTINGS)
    ordinary = angular_censor.advance(original, end, **SETTINGS)
    np.testing.assert_array_equal(fixed[:, :2], ordinary[:, :2])
    np.testing.assert_array_equal(fixed[:, 2], original[:, 2])
    assert np.all(fixed[:, 1] == 1.)
    assert np.any(fixed[:, 2] != ordinary[:, 2])


def test_dispersion_is_circular_and_uses_the_entire_legal_prefix():
    prefix = np.array([[np.pi - .1, -np.pi + .1, np.pi],
                       [np.pi, np.pi, np.pi]])
    state = angular_mobility.initialize(prefix, mode="dispersion", **SETTINGS)
    shifted = angular_mobility.initialize(prefix + 2. * np.pi, mode="dispersion", **SETTINGS)
    expected = 2. * (1. - np.cos(.1)) / 3.
    np.testing.assert_allclose(state[:, 2], [expected, 0.], atol=1e-15)
    np.testing.assert_allclose(shifted[:, 2], state[:, 2], atol=1e-15)
    updated = angular_mobility.advance(state, np.array([1., -1.]), mode="dispersion", **SETTINGS)
    np.testing.assert_array_equal(updated[:, 2], state[:, 2])


def test_unsupported_mode_is_rejected():
    with pytest.raises(ValueError, match="mobility"):
        angular_mobility.initialize(np.zeros((1, 3)), mode="unknown", **SETTINGS)
