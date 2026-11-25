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
