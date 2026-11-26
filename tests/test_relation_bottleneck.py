import torch

from prism.relation_bottleneck import oxygen_nitrogen_pairs, relation_target


def test_oxygen_nitrogen_support_excludes_duplicate_atom_and_padding():
    ref = torch.tensor([[[0., 0., 0.], [.31, 0., 0.], [.31, 0., 0.],
                         [.30, 0., 0.], [.80, 0., 0.], [.26, 0., 0.]]])
    names = torch.tensor([[31, 131, 131, 131, 131, 131]])
    elem = torch.tensor([[4, 3, 3, 3, 3, 3]])
    resid = torch.tensor([[1, 6, 6, 2, 8, 11]])
    index = torch.tensor([[10, 11, 11, 13, 14, -1]])
    exact = ref[:, None].repeat(1, 2, 1, 1)
    exact[:, 1, 1:3, 0] += .1
    fields, valid, roles = oxygen_nitrogen_pairs(exact, ref, elem, names, resid, names * 0 + 1, index)
    assert valid.tolist() == [[True]]
    assert roles.tolist() == [[1]]
    torch.testing.assert_close(fields[0, :, 0, 0], torch.tensor([.31, .41]))
    moved, _, _ = oxygen_nitrogen_pairs(exact + 2., ref + 2., elem, names, resid, names * 0 + 1, index)
    torch.testing.assert_close(moved, fields, atol=1e-6, rtol=1e-6)


def test_auxiliary_geometry_targets_mask_unobserved_roles():
    x = torch.tensor([[[[1., 3.], [3., 7.]], [[1., 5.], [5., 9.]]]])
    valid = torch.tensor([[True, False]])
    role = torch.tensor([[1, 1]])
    target, mask = relation_target(x, valid, role)
    assert mask.tolist() == [[False, False, True, True, False, False]]
    torch.testing.assert_close(target[:, :, 2:4], torch.tensor([[[1., 3.], [1., 5.]]]))
    assert (target[:, :, [0, 1, 4, 5]] == 0).all()


def test_zero_initialized_bottleneck_replays_parent_state_after_bundle_restore():
    from prism.contact_aware_support import ContactAwareSelector
    from prism.edge_projection import SelectedEdgeGeometry
    from prism.peptide_neighborhoods import PeptideSelector, SelectedPeptideGeometry
    from prism.regime_rollout import RegimeRollout
    from prism.relational_rollout import RelationalProjection
    from prism.relation_bottleneck import RelationBottleneck
    from prism.sparse_anchors import AnchorGeometry, SparseAnchorForecaster
    from scripts.audit_contact_rollout_runtime import assemble_bundle

    arch = dict(base_coordinates=4, base_atoms=4, base_width=12, dimension=32,
                geometry_width=12, anchors_per_slot=3, edge_width=12, reuse_penalty=.8,
                capacity=8, edge_channels=4, peptide=dict(per_slot=1, channels=6, use_groups=True),
                relation_bottleneck=True)
    stats = torch.stack((torch.zeros(10, 2), torch.ones(10, 2)), dim=1)
    mean = torch.arange(30) / 20
    scale = torch.full((30,), 2.)
    active = torch.arange(10) == 9
    contact = ContactAwareSelector(RelationalProjection(4, 4, 12), 12, edge_width=12)
    selector = PeptideSelector(contact, 12, 1, True)
    edge = SelectedEdgeGeometry(AnchorGeometry(32, 12), ~active, stats, mean, scale, 4)
    branch = RelationBottleneck(SelectedPeptideGeometry(edge, active, 6), 32, mean, scale)
    model = SparseAnchorForecaster(selector, branch, RegimeRollout(32), torch.zeros(30), torch.ones(30), 8)
    recovered, _ = assemble_bundle(dict(model=model.state_dict(), architecture=arch, stats=stats), "cpu")
    torch.testing.assert_close(recovered.geometry.prior_mean, mean)
    xyz = torch.randn(1, 3, 4, 8, 3)
    idx = torch.arange(32).reshape(1, 4, 8)
    shapes = (xyz, xyz[:, 0], torch.full_like(idx, 2), torch.full_like(idx, 7),
              idx, torch.ones_like(idx), idx, torch.tensor([9]))
    with torch.inference_mode():
        prior = branch.project_prior(shapes)
        torch.testing.assert_close(recovered.geometry(*shapes), prior)
