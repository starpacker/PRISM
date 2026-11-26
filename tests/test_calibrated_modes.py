import torch
from prism.calibrated_modes import AdjustedRegimeRollout


def test_history_adjustment_changes_only_selected_tasks_and_does_not_change_conditional_paths():
    net = AdjustedRegimeRollout(8).eval()
    h = torch.randn(2, 3, 8)
    q = torch.tensor([9, 5])
    temp = torch.tensor([400., 410.])
    mode = torch.tensor([[2], [1]])
    noise = torch.randn(2, 1, 16, 8, 2)
    p, drift, std = net.components(h, q, temp)
    path = net(h, q, temp, 16, 1, regime=mode, noise=noise)
    with torch.no_grad():
        net.adjustment[-1].bias[:] = torch.tensor([1., 2., 3., 4.])
    changed, slip, sigma = net.components(h, q, temp)
    assert not torch.equal(p[0], changed[0])
    assert torch.equal(p[1], changed[1])
    assert torch.equal(drift, slip)
    assert torch.equal(std, sigma)
    torch.testing.assert_close(path, net(h, q, temp, 16, 1, regime=mode, noise=noise), atol=0, rtol=0)
