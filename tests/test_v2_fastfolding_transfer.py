import numpy as np
import pytest


def test_transfer_generates_persistence_from_the_registered_prefix_only():
    from scripts.v2_benchmark_fastfolding_transfer import predict_prefix

    row = {"case_id": "T01/probe", "observed_nm": [[1., 2.], [1.4, 2.3], [1.2, 2.5]]}
    result = predict_prefix(row, [{}, {}], width=3, horizon=4)
    assert len(result) == 2
    np.testing.assert_array_equal(result[0]["persistence"][0], np.full((1, 4), 1.2))
    np.testing.assert_array_equal(result[1]["persistence"][0], np.full((1, 4), 2.5))
    with pytest.raises(ValueError, match="prefix"):
        predict_prefix(row, [{}, {}], width=4, horizon=4)
