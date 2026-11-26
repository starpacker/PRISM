import torch

from prism.sparse_anchors import AnchorGeometry, expand_slots


def test_expand_keeps_support_and_masks_used_and_padded_atoms():
    index = torch.tensor([[[4, 1], [1, 2]], [[2, -1], [0, 1]]])
    scores = torch.tensor([[[1., 3., 2., 5., 8.], [7., 5., 2., 4., 3.]],
                           [[1., 3., 2., -torch.inf, -torch.inf], [7., 5., 2., -torch.inf, -torch.inf]]])
    got = expand_slots(index, scores, 5)
    torch.testing.assert_close(got[:, :, :2], index)
    assert got.tolist() == [[[4, 1, 3, 2, 0], [1, 2, 0, 3, 4]],
                            [[2, -1, 1, 0, -1], [0, 1, 2, -1, -1]]]


def test_anchor_geometry_is_rigid_invariant_framewise_and_excludes_padding():
    gen = torch.Generator().manual_seed(92)
    xyz = torch.randn(2, 3, 4, 4, 3, generator=gen)
    ref = torch.randn(2, 4, 4, 3, generator=gen)
    elem = torch.randint(1, 10, (2, 4, 4), generator=gen)
    elem[0, 2] = -1
    elem[1, 0, -1] = -1
    index = torch.arange(16).reshape(1,4,4).expand(2,-1,-1).clone().masked_fill(elem < 0, -1)
    names = torch.randint(1, 20, (2, 4, 4), generator=gen)
    resid = torch.arange(4).expand_as(names)
    roles = torch.randint(0, 3, (2, 4, 4), generator=gen)
    task = torch.tensor([4, 9])
    net = AnchorGeometry(64)
    z = net(xyz, ref, elem, names, resid, roles, index, task)
    rotation = torch.linalg.qr(torch.randn(2, 3, 3, 3, generator=gen))[0]
    moved = torch.einsum('btski,btij->btskj', xyz, rotation) + torch.randn(2, 3, 1, 1, 3, generator=gen)
    moved[:, :, 2] = torch.where((elem[:,None,2,:,None] < 0), 999., moved[:, :, 2])
    moved_ref = -ref + torch.randn(2, 1, 1, 3, generator=gen)
    moved_ref[0, 2] = -999.
    changed = net(moved, moved_ref, elem, names, resid, roles, index, task)
    assert z.shape == (2, 3, 64)
    torch.testing.assert_close(changed, z, atol=3e-6, rtol=3e-6)
    torch.testing.assert_close(net(xyz[:, :1], ref, elem, names, resid, roles, index, task), z[:, :1])
    z.square().mean().backward()
    assert net.pool_keys.grad is not None and net.pool_keys.grad.abs().sum() > 0


def test_pooling_handles_slots_with_only_repeated_atom():
    net = AnchorGeometry(32)
    xyz = torch.ones(2, 1, 4, 2, 3)
    index = torch.zeros(2, 4, 2, dtype=torch.long)
    z = net(xyz, xyz[:,0], index, index, index, index, index, torch.tensor([1, 3]))
    assert torch.isfinite(z).all()


def test_forecaster_accepts_only_legal_history_and_replays_same_noisy_prefix():
    from prism.regime_rollout import RegimeRollout
    from prism.relational_rollout import RelationalProjection
    from prism.sparse_anchors import SparseAnchorForecaster

    gen = torch.Generator().manual_seed(46)
    history = torch.randn(2, 3, 14, 3, generator=gen)
    data = (history, torch.ones(2, 14, dtype=torch.long),
            torch.arange(14).expand(2, -1), torch.zeros(2, 14, dtype=torch.long),
            torch.tensor([2, 4]), torch.tensor([400., 460.]))
    meta = dict(reference=torch.randn(2, 14, 3, generator=gen), names=data[1],
                origin=torch.tensor([2., 36.]))
    model = SparseAnchorForecaster(RelationalProjection(32, 4), AnchorGeometry(8),
                                   RegimeRollout(8), torch.zeros(6), torch.ones(6), 7).eval()
    regime = torch.tensor([[1, 2], [0, 1]])
    noise = torch.randn(2, 2, 16, 8, 2, generator=gen)
    z, ids, path = model(*data, **meta, steps=16, draws=2, regime=regime, noise=noise)
    z2, ids2, prefix = model(*data, **meta, steps=4, draws=2, regime=regime, noise=noise[:, :, :4])
    assert ids.shape == (2, 4, 7)
    assert path.shape == (2, 2, 16, 8)
    torch.testing.assert_close(z, z2)
    torch.testing.assert_close(ids, ids2)
    torch.testing.assert_close(prefix, path[:, :, :4])

    import pytest
    with pytest.raises(ValueError, match="three"):
        model(torch.cat((history, history[:, :1]), 1), *data[1:], **meta, steps=4, draws=2)
