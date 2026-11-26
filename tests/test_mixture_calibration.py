import torch

from prism.mixture_calibration import event_probability, mixture_crps, transitions


def test_event_probability_matches_dwell_contact_and_order_with_separated_paths():
    z = torch.zeros(5, 1, 17, 2)
    z[0, 0, 2:5, 0] = .5
    z[1, 0, :, 0] = .7
    z[1, 0, 12:15, 0] = .9
    z[2, 0, 1:4] = .6
    z[3, 0, 1:4, 0] = .6
    z[3, 0, 2:5, 1] = .6
    z[4, 0, :, 0] = .5
    z[4, 0, 2:5, 0] = .1
    got = event_probability(z, torch.tensor([3, 5, 8, 8, 9]), .002)
    torch.testing.assert_close(got[:, 0], torch.tensor([1., 1., 0., 1., 1.]), atol=1e-5, rtol=1e-5)


def test_mixture_loss_backpropagates_to_other_components_and_weights():
    logits = torch.tensor([[0., 0.]], requires_grad=True)
    path = torch.full((1, 2, 17, 2), .2)
    path[:, 1, 3:8, 0] = .28
    path.requires_grad_()
    p = (logits.softmax(-1) * event_probability(path, torch.tensor([3]), .03)).sum()
    (p ** 2).backward()
    assert logits.grad[0, 1] > 0
    assert path.grad[0, 1].abs().sum() > 0


def test_weighted_crps_is_a_proper_mixture_score():
    x = torch.tensor([[[0.], [2.]]])
    y = torch.tensor([[0.]])
    assert torch.isclose(mixture_crps(x, y, torch.tensor([[.75, .25]]))[0, 0], torch.tensor(.125))


def test_entry_exit_are_independent_quantities():
    y = torch.zeros(1, 1, 17, 2)
    y[0, 0, 4:7, 0] = .5
    entered, exited = transitions(y, torch.tensor([3]), None)
    assert entered[0, 0, :, 0].nonzero().flatten().tolist() == [3]
    assert exited[0, 0, :, 0].nonzero().flatten().tolist() == [6]


def test_free_mixture_draws_are_independent_of_supervision_targets():
    from prism.regime_rollout import RegimeRollout
    from scripts.train_mixture_calibration import Encoded, weights_and_paths

    model = RegimeRollout(4).eval()
    history = torch.randn(2, 3, 4)
    task = torch.tensor([3, 5])
    temp = torch.tensor([300., 400.])
    origin = torch.tensor([2., 36.])
    data = Encoded(history, task, temp, origin, torch.randn(2, 17, 2))
    rearranged = Encoded(history, task, temp, origin, -data.truth.flip(0))
    torch.manual_seed(18)
    a = weights_and_paths(model, data, 2)
    torch.manual_seed(18)
    b = weights_and_paths(model, rearranged, 2)
    for before, after in zip(a, b, strict=True):
        torch.testing.assert_close(before, after)
