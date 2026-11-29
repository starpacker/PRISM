import numpy as np
import pytest

from prism.v3.t16_empirical_blocks import build_bank, EmpiricalBlocks


def test_matching_anchor_replays_the_whole_physical_block():
    a = np.array([[.9, 1., .1], [.9, 1., .1], [.8, 1.02, .2],
                  [.7, 1.04, .3], [.7, 1.04, .4], [.6, 1.05, .3]])
    model = EmpiricalBlocks(build_bank([(a, [1., 2., 3.], "fit-a")], max_block=3, stride=1))
    noise = np.zeros((1, 2, 3))
    result = model.rollout(a[None, :3], [[1., 2., 3.]], [2], [[10, 10]], ["development"],
                           noise, block=3, neighbours=1)
    assert np.allclose(result[0, 0], a[3:])
    assert np.array_equal(result[0, 0], result[0, 1])


def test_query_cluster_cannot_be_its_own_donor():
    a = np.tile([.9, 1., .1], (7, 1))
    b = a.copy()
    b[3:, 1] = 1.08
    meta = [1., 2., 3.]
    model = EmpiricalBlocks(build_bank([(a, meta, "a"), (b, meta, "b")], max_block=3, stride=4))
    result = model.rollout(a[None, :3], [meta], [2], [[10, 10]], ["a"],
                           np.zeros((1, 1, 3)), block=3, neighbours=12)
    assert np.allclose(result[0, 0, :, 1], 1.08)
    np.testing.assert_allclose(result[..., [0, 2]]*10, np.rint(result[..., [0, 2]]*10))
    single = EmpiricalBlocks(build_bank([(a, meta, "a")], max_block=3, stride=4))
    with pytest.raises(ValueError, match="disjoint"):
        single.rollout(a[None, :3], [meta], [2], [[10,10]], ["a"], np.zeros((1, 1, 3)), block=3, neighbours=1)


def test_second_block_is_drawn_from_the_generated_state():
    a = np.array([[.9, 1.00, .1], [.9, 1.01, .1], [.8, 1.02, .2], [.7, 1.04, .3], [.7, 1.06, .4],
                  [.6, 1.08, .3], [.5, 1.10, .5], [.4, 1.13, .5], [.4, 1.15, .6]])
    model = EmpiricalBlocks(build_bank([(a, [1., 2., 3.], "fit-a")], max_block=3, stride=1))
    result = model.rollout(a[None, :3], [[1., 2., 3.]], [2], [[10, 10]], ["development"],
                           np.zeros((1, 1, 6)), block=3, neighbours=1)
    # the first block replays a[3:6]; the second anchor is found from that generated state and clock
    assert np.allclose(result[0, 0], a[3:9])
