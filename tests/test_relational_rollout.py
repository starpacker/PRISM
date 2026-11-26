import torch

from prism.relational_rollout import CoupledGLE, RelationalProjection


def inputs():
    torch.manual_seed(8)
    xyz = torch.randn(2, 3, 37, 3)
    ids = torch.arange(37).expand(2, -1)
    roles = torch.zeros_like(ids)
    roles[:, 2:5] = 1
    roles[:, 11:14] = 2
    return xyz, torch.full_like(ids, 2), ids, roles, torch.tensor([4, 8]), torch.tensor([320., 450.])


def test_symmetric_query_swaps_roles_but_directional_order_keeps_them():
    model = RelationalProjection().eval()
    xyz, elem, resid, role, task, temp = inputs()
    names = torch.full_like(elem, 12)
    first, index = model(xyz, elem, resid, role, task, temp, reference=xyz[:, 0], names=names)
    swap = torch.where(role == 0, 0, 3 - role)
    latter, other = model(xyz, elem, resid, swap, task, temp, reference=xyz[:, 0], names=names)
    torch.testing.assert_close(first[0], latter[0])
    torch.testing.assert_close(index[0], other[0])
    assert not torch.allclose(first[1], latter[1])


def test_fixed_support_ignores_discarded_coordinates_and_rigid_motion():
    model = RelationalProjection().eval()
    xyz, elem, resid, role, task, temp = inputs()
    indices = torch.arange(16)[None, None].expand(2, 4, -1)
    reference, names = xyz[:, 0].clone(), torch.ones_like(elem)
    first, _ = model(xyz, elem, resid, role, task, temp, reference=reference, names=names, fixed=indices)
    changed = xyz + torch.tensor([2., 1., -4.])
    changed[:, :, 16:] += 36.
    latter, _ = model(changed, elem, resid, role, task, temp, reference=reference, names=names, fixed=indices)
    torch.testing.assert_close(first, latter, atol=2e-6, rtol=2e-6)


def test_coupled_rollout_keeps_same_prefix_and_allows_memory_ablation():
    model = CoupledGLE(8)
    q = torch.randn(2, 3, 8)
    task = torch.tensor([0, 4])
    temperature = torch.tensor([320., 450.])
    noise = torch.randn(2, 4, 16, 8, 2)
    long = model(q, task, temperature, 16, 4, noise=noise)
    short = model(q, task, temperature, 4, 4, noise=noise[:, :, :4])
    torch.testing.assert_close(long[:, :, :4], short)
    erased = q.clone()
    erased[:, 0] = erased[:, 1]
    ablated = model(q, task, temperature, 16, 4, noise=noise, zero_aux=True)
    equivalent = model(erased, task, temperature, 16, 4, noise=noise)
    torch.testing.assert_close(ablated, equivalent)
    assert not torch.allclose(long, ablated)


def test_hard_readout_matches_event_dwell_and_order():
    from scripts.evaluate_relational_rollout import hard_readout
    values = torch.zeros((4, 2, 17, 2))
    tasks = torch.tensor([5, 7, 8, 9])
    values[0, 0, 4:7, 0] = .9
    values[0, 1, 4:6, 0] = .9
    values[1, 0, 1:4, 0] = .5
    values[1, 1, 1:3, 0] = .5
    values[2, 0, 2:7, 0] = .5
    values[2, 0, 3:7, 1] = .5
    values[2, 1, 2:7, :] = .5
    values[3] = .5
    values[3, 0, 4:7, 0] = 0.
    values[3, 1, 4:6, 0] = 0.
    torch.testing.assert_close(hard_readout(values,tasks),torch.tensor([[1.,0.]]).expand(4,2))


def test_rollout_rejects_frames_beyond_licensed_history():
    import pytest

    q = torch.zeros((2, 4, 8))
    with pytest.raises(ValueError, match="three"):
        CoupledGLE(8)(q, torch.tensor([0, 1]), torch.tensor([320., 320.]), 16, 2)
