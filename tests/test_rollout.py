import numpy as np
import pytest

from prism.dynamics import LinearDynamics, generate
from prism.projector import MappingSpec


def test_projection_is_mass_weighted_and_equivariant():
    mapping = MappingSpec.uniform(np.array([1, 3, 2, 2]), 2)
    xyz = np.arange(12.).reshape(4, 3)
    np.testing.assert_allclose(mapping.apply(xyz)[0], (xyz[0] + 3 * xyz[1]) / 4)
    rotation = np.array([[0., -1., 0], [1., 0, 0], [0, 0, 1]])
    np.testing.assert_allclose(mapping.apply(xyz @ rotation + 3), mapping.apply(xyz) @ rotation + 3)
    assert mapping.mapping_hash == MappingSpec.uniform(np.array([1, 3, 2, 2]), 2).mapping_hash


def test_rollout_history_validation_reproducibility_and_seed():
    rng = np.random.default_rng(42)
    trajectory = rng.normal(size=(40, 3, 3))
    model = LinearDynamics.fit([trajectory], history=2)
    with pytest.raises(ValueError, match="exactly"):
        generate(model, trajectory[:3], 8, 4, 30)
    result = generate(model, trajectory[:2], 8, 4, 30)
    assert result.shape == (4, 8, 3, 3) and np.isfinite(result).all()
    np.testing.assert_array_equal(result, generate(model, trajectory[:2], 8, 4, 30))
    assert not np.array_equal(result, generate(model, trajectory[:2], 8, 4, 31))
    np.testing.assert_array_equal(result[:, :1], generate(model, trajectory[:2], 1, 4, 30))
