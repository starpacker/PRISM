import numpy as np

from scripts import v2_benchmark_atlas_rotamer as rot


def test_rotamer_cores_and_dwell_require_same_different_basin():
    values = np.deg2rad([60, -60, 179, -179, 0, 120, -120, 14, 16])
    assert rot.core(values).tolist() == [1, 0, 2, 2, -1, -1, -1, -1, 1]
    # -60 to +60 followed by 180 is not two frames in one new core.
    rows = np.deg2rad([[60, 180, 0, 180, 179], [-60, 0, 60, 0, -60]])
    truth = rot.onsets(rows, 0)
    np.testing.assert_array_equal(truth, [[False,False,False,True], [False]*4])
    assert rot.initial_basin(np.deg2rad([60,0])) is None
    assert rot.initial_basin(np.deg2rad([179,-179])) == 2
