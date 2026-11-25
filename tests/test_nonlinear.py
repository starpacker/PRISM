import json

import numpy as np

from scripts.run_nonlinear import candidate_maps, survival


def test_candidate_maps_serialize_for_all_budgets():
    for k in (2, 4, 6):
        candidates = candidate_maps(k, 8)
        assert all(len(set(mapping)) == k for mapping in candidates)
        assert json.loads(json.dumps(candidates)) == [list(mapping) for mapping in candidates]


def test_survival_uses_common_anchor_and_keeps_right_censoring():
    paths = np.array([[1., -1., 1.], [1., 1., 1.], [1., 1., 1.]])
    np.testing.assert_allclose(survival(paths, [1, 1, -1]), [2 / 3, 1 / 3, 1 / 3])
