import torch

from prism.regime_rollout import RegimeRollout, first_dwell, regime_labels, utility_rank


def test_regime_dwell_handles_contact_direction_and_event_order():
    path = torch.zeros(3, 17, 2)
    path[0, :, 0] = .75
    path[0, 6:9, 0] = .9
    path[1, 3:6, 1] = .5
    path[1, 4:7, 0] = .5
    path[2, :, 0] = .5
    path[2, 11:14, 0] = .1
    task = torch.tensor([5, 8, 9])
    assert first_dwell(path, task).tolist() == [6, 0, 11]
    assert regime_labels(path, task, torch.ones(3)).tolist() == [2, 0, 3]


def test_utility_gradient_promotes_the_lower_error_support():
    scores = torch.tensor([[0., 0.]], requires_grad=True)
    cost = torch.tensor([[.9, .1]], requires_grad=True)
    utility_rank(scores, cost).backward()
    assert scores.grad[0, 0] > 0 and scores.grad[0, 1] < 0
    assert cost.grad is None


def test_generated_prefix_uses_only_the_observed_input_and_explicit_noise():
    torch.manual_seed(11)
    model = RegimeRollout(8).eval()
    hist = torch.randn(2, 3, 8)
    task = torch.tensor([4, 7])
    temp = torch.tensor([320., 450.])
    noise = torch.randn(2, 5, 16, 8, 2)
    regime = torch.tensor([[0, 1, 2, 1, 0], [0, 1, 2, 3, 1]])
    a = model(hist, task, temp, 16, 5, noise=noise, regime=regime)
    b = model(hist, task, temp, 6, 5, noise=noise[:, :, :6], regime=regime)
    torch.testing.assert_close(a[:, :, :6], b)
    assert torch.isfinite(a).all()
    assert a.shape == (2, 5, 16, 8)


def test_dwell_duration_counts_only_paths_matching_the_registered_event():
    from prism.regime_rollout import longest_dwell
    y = torch.zeros((3,17,2))
    y[0,5:10,0] = .6
    y[1,5:7,0] = .6
    y[2,2:10,1] = .6
    y[2,3:12,0] = .6
    assert longest_dwell(y,torch.tensor([3,3,8])).tolist() == [5,0,0]
