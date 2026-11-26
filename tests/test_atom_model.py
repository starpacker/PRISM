import pytest
import torch

from prism.atom_model import AtomModel


def inputs():
    generator = torch.Generator().manual_seed(17)
    xyz = torch.randn(2, 3, 22, 3, generator=generator)
    elem = torch.randint(1, 10, (2, 22), generator=generator)
    resid = torch.arange(22).expand(2, -1) // 2
    role = torch.zeros(2, 22, dtype=torch.long)
    role[:, 2:4] = 1
    role[:, 12:14] = 2
    elem[1, 17:] = -1
    return xyz, elem, resid, role, torch.tensor([4, 8]), torch.tensor([320., 450.])


@pytest.mark.parametrize('mode', ['aligned', 'wide'])
def test_independent_frame_rigid_transforms_preserve_paths(mode):
    xyz, *static = inputs()
    torch.manual_seed(3)
    model = AtomModel(mode=mode, slots=3, k=4).eval()
    rotation = torch.linalg.qr(torch.randn(2, 3, 3, 3)).Q
    transformed = xyz @ rotation + torch.randn(2, 3, 1, 3)
    torch.manual_seed(9)
    pred, support, code = model(xyz, *static, horizon=5, draws=3)
    torch.manual_seed(9)
    other, selected, other_code = model(transformed, *static, horizon=5, draws=3)
    torch.testing.assert_close(support, selected)
    torch.testing.assert_close(code, other_code, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(pred, other, rtol=1e-4, atol=1e-5)
    assert pred.shape == (2, 3)
    assert not torch.equal(pred[:, 0], pred[:, 1])


def test_clamped_support_excludes_all_other_geometry_and_route_inputs():
    xyz, elem, resid, role, task, temp = inputs()
    model = AtomModel(slots=2, k=4).eval()
    fixed = torch.tensor([[[1, 2, 3, 4], [2, 3, 4, 5]]]).expand(2, -1, -1)
    torch.manual_seed(57)
    out = model(xyz, elem, resid, role, task, temp, intervention=fixed)
    xyz[:, :, 6:] += 1e4
    torch.manual_seed(57)
    other = model(xyz, elem, resid, role, task, temp,
                  route_task=1-task+8, route_role=2-role, intervention=fixed)
    for before, after in zip(out, other):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
    xyz[:, :, 2, 1] += 5
    assert not torch.allclose(model(xyz, elem, resid, role, task, temp,
                                    intervention=fixed)[2], out[2])


def test_universal_state_ignores_query_and_operand_roles():
    xyz, elem, resid, role, task, temp = inputs()
    model = AtomModel(mode='universal').eval()
    _, support, code = model(xyz, elem, resid, role, task, temp)
    _, moved, other = model(xyz, elem, resid, role.roll(7, 1), task.flip(0), temp)
    assert torch.equal(support, moved)
    assert torch.equal(code, other)


def test_backward_reaches_selector_and_exploration_is_training_only():
    args = inputs()
    torch.manual_seed(10)
    model = AtomModel(slots=2, k=4)
    clean = model(*args)
    clean[0].square().mean().backward()
    assert sum(p.grad.abs().sum() for p in model.router.parameters() if p.grad is not None) > 0
    assert not torch.equal(clean[1], model(*args, exploration=2.0)[1])
    model.eval()
    assert torch.equal(clean[1], model(*args, exploration=2.0)[1])


def test_short_support_wide_and_removed_slot_are_auditable():
    xyz, elem, resid, role, task, temp = inputs()
    elem[1, 3:] = -1
    model = AtomModel(slots=2, k=5)
    _, support, _ = model(xyz, elem, resid, role, task, temp)
    assert ((support[1] >= 0).sum(-1) == 3).all()
    pred, removed, _ = model(xyz, elem, resid, role, task, temp,
                             intervention='remove_slot:1')
    assert torch.isfinite(pred).all()
    assert (removed[:, 1] == -1).all()
    _, wide, _ = AtomModel('wide')(xyz, elem, resid, role, task, temp)
    assert torch.equal(wide[:, 0], torch.where(elem >= 0, torch.arange(22), -1))


def test_rejects_future_frames():
    xyz, *static = inputs()
    with pytest.raises(ValueError, match='three|3'):
        AtomModel()(torch.cat([xyz, xyz[:, -1:]], 1), *static)
