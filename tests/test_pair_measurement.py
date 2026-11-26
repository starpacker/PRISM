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
