import torch

from prism.peptide_neighborhoods import pack_neighborhoods, peptide_angles, peptide_motifs


def test_peptide_neighborhood_does_not_cross_geometric_chain_break():
    xyz = torch.tensor([[[0., .1, 0.], [.10, .10, 0.], [.15, 0., 0.], [.15, 0., .1],
                         [.28, 0., 0.], [.33, .1, 0.], [.43, .1, .05], [.50, .1, .1],
                         [.90, 0., 0.], [1., .1, 0.], [1.1, .1, .1], [1.15, 0., 0.],
                         [0., 0., 0.]]])
    names = torch.tensor([[131, 7, 67, 31] * 3 + [0]])
    elem = torch.tensor([[3, 2, 2, 4] * 3 + [-1]])
    resid = torch.tensor([[0]*4 + [1]*4 + [2]*4 + [-1]])
    motifs = peptide_motifs(xyz, elem, names, resid)
    assert motifs.tolist() == [[[-1, 0, 1, 2, 3, 4], [2, 4, 5, 6, 7, -1], [-1, 8, 9, 10, 11, -1]]]
    angle, known = peptide_angles(xyz[:, None], motifs)
    assert known.tolist() == [[[False, True], [True, False], [False, False]]]
    assert torch.equal(angle[:, :, 2], torch.zeros(1, 1, 4))
    shift = xyz.new_tensor([1., 2., 3.])
    moved, _ = peptide_angles((xyz + shift)[:, None], motifs)
    torch.testing.assert_close(angle, moved, atol=1e-6, rtol=1e-6)


def test_whole_groups_are_packed_before_singles_with_overlap_between_slots():
    base = torch.tensor([[[10, 11, 12, 13, 14, 15, 16], [11, 12, 13, 14, 15, 16, 17]]]*2)
    groups = torch.tensor([[[2, 4, 5, 6, 7, -1], [-1, 0, 1, 2, 3, 4]]]*2)
    score = torch.tensor([[2., 1.], [2., 1.]])
    selected = pack_neighborhoods(base, groups, score, torch.tensor([True, False]), 1)
    assert selected.shape == base.shape
    assert selected[0].tolist() == [[2, 4, 5, 6, 7, 10, 11], [0, 1, 2, 3, 4, 11, 12]]
    assert torch.equal(selected[1], base[1])


def test_padding_and_partial_backbone_cannot_manufacture_torsions():
    ref = torch.zeros(1, 4, 3)
    elem = torch.tensor([[3, 2, 2, -1]])
    resid = torch.tensor([[0, 0, 0, -1]])
    names = torch.tensor([[131, 7, 67, 0]])
    motifs = peptide_motifs(ref, elem, names, resid)
    assert motifs.tolist() == [[[-1]*6]]
    encoded, mask = peptide_angles(ref[:, None], motifs)
    assert not mask.any()
    assert torch.isfinite(encoded).all()


def test_runtime_restores_the_shared_peptide_selector_and_geometry():
    from prism.contact_aware_support import ContactAwareSelector
    from prism.edge_projection import SelectedEdgeGeometry
    from prism.peptide_neighborhoods import PeptideSelector, SelectedPeptideGeometry
    from prism.regime_rollout import RegimeRollout
    from prism.relational_rollout import RelationalProjection
    from prism.sparse_anchors import AnchorGeometry, SparseAnchorForecaster
    from scripts.audit_contact_rollout_runtime import assemble_bundle

    architecture = dict(base_coordinates=4, base_atoms=4, base_width=12, dimension=16,
                        geometry_width=12, anchors_per_slot=3, edge_width=12,
                        reuse_penalty=.8, capacity=8, edge_channels=4,
                        peptide=dict(per_slot=1, channels=6, use_groups=True))
    stats = torch.stack((torch.zeros(10, 2), torch.ones(10, 2)), dim=1)
    mean, scale = torch.zeros(14), torch.ones(14)
    shape = torch.tensor([False]*7 + [True]*3)
    contact = ContactAwareSelector(RelationalProjection(4, 4, 12), 12, edge_width=12)
    selector = PeptideSelector(contact, 12, 1, True)
    edge = SelectedEdgeGeometry(AnchorGeometry(16, 12), ~shape, stats, mean, scale, 4)
    geometry = SelectedPeptideGeometry(edge, shape, 6)
    model = SparseAnchorForecaster(selector, geometry, RegimeRollout(16), mean, scale, 8)
    copy, _ = assemble_bundle(dict(model=model.state_dict(), architecture=architecture, stats=stats), "cpu")
    assert copy.selector.use_groups
    assert torch.equal(copy.geometry.active, shape)
    assert torch.equal(copy.selector.rank[0].weight, selector.rank[0].weight)


def test_swap_restores_original_roles_on_acquired_indices_only():
    from types import SimpleNamespace
    import numpy as np

    from scripts.audit_peptide_information import apply_original_roles

    query = SimpleNamespace(mask=np.array([0, 1, 2]))
    rows = [(None, query, 2, 0.)] * 2
    with torch.inference_mode():
        data = SimpleNamespace(index=torch.tensor([[[2, 1]], [[1, 2]]]),
                               role=torch.zeros(2, 1, 2, dtype=torch.long))
    apply_original_roles(data, rows, ("other", None), "cpu")
    assert data.role.tolist() == [[[2, 1]], [[0, 0]]]
