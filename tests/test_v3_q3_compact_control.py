import numpy as np

from prism.v3 import q3_compact_control as compact
from prism.v3 import q3_partition_memory as original


def test_20_byte_specialist_replays_the_32_byte_original_exactly():
    rng = np.random.default_rng(301)
    components = rng.binomial([40, 120], [.5, .2], size=(600, 2))
    total, group = components.sum(-1), components[:, 0]
    settings = dict(width=21, dt=.1, half=(.7, .3))
    model = original.fit_partition_memory([(total, group, 160, 40)], **settings)
    observation = total[:63].reshape(3, 21), group[:63].reshape(3, 21)
    count, moments = compact.initialize(*observation, 160, 40, .1, (.7, .3))
    assert count.dtype == np.uint16 and moments.dtype == np.float64
    assert count[0].nbytes + moments[0].nbytes == 20
    noise = rng.standard_normal((3, 8, 50, 2))
    expected = original.rollout(model, *observation, 160, 40, noise)
    result = compact.rollout(model, *observation, 160, 40, noise)
    for actual, archived in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, archived)
