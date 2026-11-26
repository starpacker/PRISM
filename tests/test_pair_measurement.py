import torch

from prism.pair_measurement import selected_pair_distance


def test_exact_pair_distance_uses_selected_atoms_and_accepts_duplicate_slots():
    coords = torch.zeros(2, 3, 2, 2, 3)
    coords[:, :, 0, 1, 0] = torch.tensor([.7, .8, .9])
    coords[:, :, 1, 1, 0] = torch.tensor([.7, .8, .9])
    shape = torch.tensor([[[1, 2], [1, 2]], [[1, -1], [1, -1]]])
    roles = torch.tensor([[[1, 2], [1, 2]]] * 2)
    names = torch.full_like(shape, 7)
    elements = torch.full_like(shape, 2)
    value, known = selected_pair_distance(coords, elements, names, roles, shape)
    assert known.tolist() == [True, False]
    torch.testing.assert_close(value[0], torch.tensor([.7, .8, .9]))


def test_ambiguous_pair_role_does_not_splice_two_different_atoms():
    coords = torch.zeros(1, 3, 2, 2, 3)
    idx = torch.tensor([[[1, 2], [3, 2]]])
    role = torch.tensor([[[1, 2], [1, 2]]])
    names = torch.full_like(idx, 7)
    elems = torch.full_like(idx, 2)
    _, known = selected_pair_distance(coords, elems, names, role, idx)
    assert known.tolist() == [False]


def test_export_writes_the_checksum_required_by_standalone_replay(tmp_path):
    from prism.contact_aware_support import ContactAwareSelector
    from prism.regime_rollout import RegimeRollout
    from prism.relational_rollout import RelationalProjection
    from prism.sparse_anchors import AnchorGeometry, SparseAnchorForecaster
    from scripts import run_atom_alignment as ex
    from scripts.audit_measured_relation_model import export_pair_bundle

    arch = dict(base_coordinates=4, base_atoms=4, base_width=12, dimension=8,
                geometry_width=12, anchors_per_slot=3, edge_width=12, reuse_penalty=.8, capacity=8)
    stats = torch.stack((torch.zeros(10, 2), torch.ones(10, 2)), dim=1)
    selector = ContactAwareSelector(RelationalProjection(4, 4, 12), 12, edge_width=12)
    source = SparseAnchorForecaster(selector, AnchorGeometry(8,12), RegimeRollout(8),
                                  torch.zeros(6), torch.ones(6), 8)
    origin, dest = tmp_path/"source.pt", tmp_path/"measured.pt"
    torch.save(dict(model=source.state_dict(),architecture=arch,stats=stats),origin)
    ex.save(origin.with_suffix(".json"),dict(sha256=ex.sha(origin)))
    restored, scales = export_pair_bundle(origin, dest, 17, "cpu")
    assert restored.geometry.pair_query.nonzero().flatten().tolist() == [4, 5]
    torch.testing.assert_close(scales, stats)
