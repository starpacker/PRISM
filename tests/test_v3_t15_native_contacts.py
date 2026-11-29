import numpy as np

from prism.instability_data import make_geometry
from prism.v3 import t15_native_contacts as t15


def test_native_contact_counts_reproduce_registered_float32_fraction():
    rng = np.random.default_rng(20)
    positions = rng.normal(size=(8, 24, 3, 3)).astype(np.float32) * .2
    reference = positions[0, :, 1]
    pairs, margins = t15.native_edges(reference)
    groups = t15.subgroups(pairs, margins)
    counts, extra = t15.project(positions[:, :, 1], pairs, groups)
    expected = make_geometry(positions, 4)[2][:, 1]
    np.testing.assert_array_equal((counts / len(pairs)).astype(np.float32), expected)
    assert len(groups['long']) == len(groups['swap'])
    assert not set(groups['long']) & set(groups['swap'])
    assert (extra['long'] <= counts).all()


def test_temporal_lattice_state_is_twenty_bytes_and_history_is_exact():
    counts, moments = t15.time_state(np.array([[12, 17, 15]]), 20, [7., 3.])
    assert counts.nbytes + moments.nbytes == 20
    np.testing.assert_array_equal(counts, [[15, 17]])
    assert counts.dtype == np.uint16
