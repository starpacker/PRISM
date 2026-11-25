import numpy as np
import pytest

from prism.projector import MappingSpec
from prism.selection import Candidate, choose
from prism.tasks import Budget


def test_budget_filters_best_infeasible_candidate():
    a = MappingSpec.uniform(np.ones(8), 2)
    b = MappingSpec.uniform(np.ones(8), 4)
    candidates = [Candidate(a, 1, "uniform"), Candidate(a, 8, "uniform"), Candidate(b, 1, "uniform")]
    assert choose(candidates, [.5, 0., .2], Budget(4, 8, 12), "joint") == 2
    with pytest.raises(ValueError, match="no candidate"):
        choose(candidates, [.5, 0., .2], Budget(4, 8, 5), "joint")


def test_sequential_and_joint_can_differ_under_a_hard_budget():
    a = MappingSpec.uniform(np.ones(8), 2)
    b = MappingSpec.uniform(np.ones(8), 4)
    candidates = [Candidate(a, 1, "uniform"), Candidate(a, 8, "uniform"),
                  Candidate(b, 1, "uniform"), Candidate(b, 8, "uniform")]
    score = [.5, .1, .2, .09]
    budget = Budget(4, 8, 48)
    assert choose(candidates, score, budget, "joint") == 1
    assert choose(candidates, score, budget, "space_then_time") == 2
