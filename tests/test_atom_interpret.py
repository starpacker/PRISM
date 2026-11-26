import numpy as np
import pytest
import torch
from torch import nn

from scripts.interpret_atom_alignment import differential, read_completed, support_statistics


def record(task, query, indices, roles, protein="p"):
    return {"task": task, "query": query, "protein": protein, "indices": indices, "role": roles,
            "slots": [[f"chain:A:ALA:1:A{i}" for i in slot if i >= 0] for slot in indices]}


def test_support_compares_queries_within_proteins_and_ignores_padding():
    rows = [record(0, "global", [[1, 2], [2, -1]], [[1, 1], [1, 1]]),
            record(4, "pair/1", [[2, 3], [2, -1]], [[1, 0], [1, 0]]),
            record(4, "pair/2", [[2, 4], [2, -1]], [[0, 2], [0, 1]]),
            record(4, "pair/2", [[1, 3], [1, -1]], [[0, 1], [0, 0]], "other")]
    stats = support_statistics(rows)
    assert stats["tasks"]["0"]["within_slot_pair_jaccard"] == .5
    assert stats["tasks"]["4"]["selected_operand_fraction"] == .5
    assert stats["switches"]["global_local"]["union_jaccard"] == pytest.approx(1 / 3)
    assert stats["switches"]["global_local"]["proteins"] == 1
    assert stats["switches"]["local_same_operator"]["pairs"] == 1
    assert stats["selected_atom_frequencies"]["p"][0]["query_fraction"] == 1
    assert stats["selected_atom_frequencies"]["p"][0]["index"] == 2


class DistanceCode(nn.Module):
    def forward(self, xyz, *static, intervention, **kwargs):
        r = torch.linalg.vector_norm(xyz[:, -1, 1] - xyz[:, -1, 0], dim=-1)
        return None, intervention, torch.stack([r, 2 * r], -1)


def test_pair_direction_derivative_and_finite_difference_agree():
    xyz = torch.zeros(1, 3, 3, 3)
    xyz[:, -1, 1, 1] = 2.
    fixed = torch.tensor([[[0, 1]]])
    result = differential(DistanceCode(), (xyz,), fixed, ["a", "b", "c"])[0]
    pair = result["top_within_slot_pair"]
    assert pair["indices"] == [0, 1]
    np.testing.assert_allclose(pair["derivative"], [1, 2], atol=1e-6)
    np.testing.assert_allclose(pair["finite_difference"], [1, 2], atol=3e-4)
    assert result["atom_labels"] == ["a", "b"]


def test_provenance_gate_precedes_any_heldout_read(tmp_path):
    with pytest.raises(FileNotFoundError, match="frozen.json"):
        read_completed(tmp_path, tmp_path, tmp_path / "unread_manifest")
    (tmp_path / "frozen.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="evaluation.json"):
        read_completed(tmp_path, tmp_path, tmp_path / "unread_manifest")


def test_chosen_checkpoint_uses_selected_directory_and_checks_digests(tmp_path):
    import json
    from prism.atom_rich import AtomRichModel
    from scripts.interpret_atom_alignment import chosen_model, digest

    folder = tmp_path / "rich"
    folder.mkdir()
    path = folder / "aligned_1.pt"
    torch.save({"model": AtomRichModel().state_dict()}, path)
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"aligned": {"chosen": "rich"}}))
    lock = {"selection.json": digest(selection), "rich/aligned_1.pt": digest(path)}
    model, family, sha = chosen_model(tmp_path, lock, 1)
    assert isinstance(model, AtomRichModel)
    assert (family, sha) == ("rich", digest(path))
    selection.write_text(json.dumps({"aligned": {"chosen": "original"}}))
    with pytest.raises(ValueError, match="Architecture selection"):
        chosen_model(tmp_path, lock, 1)


def test_replacement_counts_ignore_slot_order():
    from scripts.interpret_atom_alignment import change_counts

    original = torch.tensor([[[0, 4, 5], [6, 2, -1], [4, 7, -1]]])
    changed = torch.tensor([[[4, 5, 9], [2, 6, -1], [4, 8, -1]]])
    assert change_counts(original, changed) == (2, 2)
