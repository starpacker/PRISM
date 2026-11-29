import numpy as np
import pytest

from prism.v3.q3_contact_exchange import balanced_exchange


def test_balance_exposes_simultaneous_formation_and_breakage():
    states = np.array([[True, False, True, False], [False, True, True, False],
                       [True, True, False, True], [False, True, False, True]])
    delta = np.diff(states.sum(-1))
    exchange = balanced_exchange(states)
    assert np.array_equal(exchange, [1, 1, 0])
    assert np.array_equal(exchange + np.maximum(delta, 0), [1, 2, 0])
    assert np.array_equal(exchange + np.maximum(-delta, 0), [1, 1, 1])


def test_exchange_respects_batch_and_named_support():
    states = np.array([[[True, False, True], [False, True, True]],
                       [[True, True, False], [True, True, True]]])
    assert np.array_equal(balanced_exchange(states, np.array([0, 1])), [[1], [0]])
    assert np.array_equal(balanced_exchange(states, np.array([0, 2])), [[0], [0]])
    with pytest.raises(ValueError, match="support"):
        balanced_exchange(states, np.array([0, 0]))
