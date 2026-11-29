import numpy as np
import torch

from prism.v3.q3_proposer import Q3Ranker, candidate_bank, encode_query


def toy():
    rng = np.random.default_rng(73)
    static = rng.uniform(0, .3, (10, 3))
    edges = np.column_stack(np.triu_indices(len(static), k=1))
    observed = rng.uniform(0, 1, (21, len(static), 3))
    return static, edges, observed


def test_q3_candidate_menu_has_hard_equal_capacity_memberships():
    static, edges, observed = toy()
    choices, features = candidate_bank(static, observed, edges, .8)
    assert len(choices) == 5
    assert features.shape == (len(edges), 10)
    for address in choices.values():
        assert len(address) == len(set(address)) == len(edges)//4
        assert all(0 <= i < len(edges) for i in address)
    np.testing.assert_array_equal(features, candidate_bank(static, observed, edges, .8)[1])


def test_task_blind_control_ignores_the_anchor_and_returns_per_candidate_scores():
    static, edges, observed = toy()
    choices, x = candidate_bank(static, observed, edges, .8)
    task = torch.tensor(encode_query(x, .8, 5., 32), dtype=torch.float32)
    model = Q3Ranker(mode="blind")
    edges = torch.tensor(x, dtype=torch.float32)
    take = torch.tensor(list(choices.values()))
    torch.testing.assert_close(model(edges, take, task), model(edges, take, task.flip(1)+3))
    assert model(edges, take, task).shape == (len(choices),)
