import numpy as np
import torch

from prism.trajectory_distillation import hard_forward_event, teacher_loss
from scripts.train_trajectory_distillation import crossfit_teacher, grouped_folds


def test_grouped_teacher_never_trains_on_a_scored_cluster():
    groups = np.repeat(np.arange(8), 4)
    task = np.tile([0, 0, 5, 5], 8)
    inputs = groups[:, None]
    labels = np.arange(len(task))

    def fit(x, y, code):
        assert len(x) == len(y)
        return code, set(x[:, 0])

    def predict(state, x, code):
        assert state[0] == code
        assert set(x[:, 0]).isdisjoint(state[1])
        return np.repeat(x, 1 if code == 5 else 8, axis=1)

    folds = grouped_folds(groups, 4)
    prediction = crossfit_teacher(inputs, labels, task, folds, fit=fit, predict=predict)
    assert prediction.shape == (len(groups), 8)
    np.testing.assert_allclose(prediction, np.repeat(inputs, 8, axis=1))
    assert all(len(set(folds[groups == g])) == 1 for g in set(groups))


def test_dwell_distillation_uses_hard_readout_with_path_and_weight_gradients():
    path = torch.full((1, 2, 17, 2), .78)
    path[:, 1, 6:9] = .803
    path.requires_grad_()
    logits = torch.tensor([[.2, -.2]], requires_grad=True)
    weight = logits.softmax(-1)
    task = torch.tensor([5])
    indicator = hard_forward_event(path, task, .035)
    torch.testing.assert_close(indicator, torch.tensor([[0., 1.]]))
    target = torch.full((1, 8), .88)
    loss = teacher_loss(path, task, weight, torch.ones(10), target, .035)
    torch.testing.assert_close(loss[0], (weight[0, 1] - .88).square())
    loss.sum().backward()
    assert path.grad.abs().sum() > 0
    assert logits.grad[0, 1] < 0


def test_distribution_distillation_zero_for_identical_empirical_distributions():
    path = torch.zeros(1, 2, 17, 2)
    path[0, 1, -1, 0] = 2.
    task = torch.tensor([4])
    weight = torch.tensor([[.5, .5]])
    estimate = teacher_loss(path, task, weight, torch.ones(10), torch.tensor([[0., 2.]]), .015)
    torch.testing.assert_close(estimate, torch.zeros(1))
    other = teacher_loss(path, task, weight, torch.ones(10), torch.tensor([[0., 0.]]), .015)
    torch.testing.assert_close(other, torch.tensor([.5]))


def test_prefix_readout_has_no_access_to_later_crossings():
    from prism.trajectory_distillation import endpoint_draws

    path = torch.zeros(3,1,17,2)
    path[0,0,5:8,0] = .3
    path[1,0,4,0] = 1.2
    path[1,0,10:,0] = torch.arange(7.)
    path[2,0,2:5] = .3  # simultaneous regional passages are never A-first
    task = torch.tensor([3,4,8])
    torch.testing.assert_close(endpoint_draws(path,task,4)[:,0],torch.tensor([0.,1.2,0.]))
    torch.testing.assert_close(endpoint_draws(path,task,7)[:,0],torch.tensor([1.,0.,0.]))
