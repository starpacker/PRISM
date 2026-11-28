from types import SimpleNamespace

import numpy as np

from prism.v3.factorized_auxiliary import operator_rows, propose_regions


def test_one_offer_per_operator_preserves_resolved_candidate_identity():
    features = np.array([[1.], [8.], [2.], [5.], [3.]])
    operators = np.array(["angle", "angle", "angle", "distance", "distance"])
    legal = np.array([True, False, True, True, True])
    ranker = SimpleNamespace(predict=lambda x: x[:, 0])
    proposals = propose_regions(features, operators, legal, {"angle": ranker, "distance": ranker})
    assert {kind: item.candidate for kind, item in proposals.items()} == {"angle": 2, "distance": 3}
    assert proposals["angle"].margin == 1.
    assert proposals["distance"].margin == 2.


def test_type_stage_has_one_row_per_legal_offer_and_type_task_interactions():
    features = np.array([[1., .1], [2., .3], [3., .5]])
    operators = np.array(["angle", "angle", "distance"])
    ranker = SimpleNamespace(predict=lambda x: x[:, 0])
    offers = propose_regions(features, operators, np.ones(3, bool), {"angle": ranker, "distance": ranker})
    kinds, scores = operator_rows(features, offers)
    assert kinds == ("distance", "angle")
    assert scores.shape[0] == 2
    assert not np.array_equal(scores[0], scores[1])
    assert offers["distance"].margin == 0.
