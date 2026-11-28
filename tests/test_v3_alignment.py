"""Verify legal inputs, task counterfactuals and physical replay."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from prism.v2.operators import Structure
from prism.v2.taskspec import parse_task
from prism.v3.alignment import AlignmentModel, build_alignment_inputs, direct_ast_mapping, propose_alignment


@pytest.fixture
def data():
    torch.set_num_threads(1)
    generator = np.random.default_rng(24)
    residues = np.repeat(np.arange(10, 20), 3)
    atom_names = np.tile(("N", "CA", "C"), 10)
    coords = generator.normal(0, .12, (30, 3))
    coords[:, 0] += np.repeat(np.arange(10) * .35, 3)
    reference = Structure(coords[None], np.ones(30), residues,
                          np.repeat(["ALA", "GLY", "TYR", "THR", "LYS"] * 2, 3),
                          atom_names, np.repeat("A", 30), np.tile(("N", "C", "C"), 10))
    observed = replace(reference, xyz_nm=coords + generator.normal(0, .02, (3, 30, 3)))
    spec = {"observable": {"op": "distance", "a": "A:11:CA", "b": "A:15:CA"},
            "prediction": {"type": "first_passage", "direction": "below", "threshold": .8,
                           "horizon_ns": 2., "dwell_ns": .2, "unit": "nm"},
            "protocol": {"observed_history_ns": .2, "stride_ns": .1}}
    return reference, observed, spec


def test_semantic_tokens_preserve_roles_numbers_and_anchors(data):
    reference, observed, spec = data
    first = build_alignment_inputs(parse_task(spec, task_id="one"), reference, observed)
    second = build_alignment_inputs(parse_task(spec, task_id="two"), reference, observed)
    assert first.tokens == second.tokens
    assert [(t.role, t.residues) for t in first.tokens if t.residues] == [
        ("operand_0", (1,)), ("operand_1", (5,))]
    assert next(t.value for t in first.tokens if t.role == "threshold") == .8
    assert next(t.value for t in first.tokens if t.role == "dwell_ns") == .2
    alternate = dict(spec, observable=dict(spec["observable"], a="A:12:CA"))
    switched = build_alignment_inputs(parse_task(alternate), reference, observed)
    assert next(t.residues for t in switched.tokens if t.role == "operand_0") == (2,)


def test_illegal_observed_window_is_rejected(data):
    reference, observed, spec = data
    extra = replace(observed, xyz_nm=np.concatenate((observed.xyz_nm, observed.xyz_nm[-1:])))
    with pytest.raises(ValueError, match="observation window"):
        build_alignment_inputs(parse_task(spec), reference, extra)


def test_rigid_motions_keep_scores_and_hard_bindings_unchanged(data):
    reference, observed, spec = data
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    shifted_reference = replace(reference, xyz_nm=reference.xyz_nm @ rotation + 7.)
    shifted_observed = replace(observed, xyz_nm=observed.xyz_nm @ rotation + np.arange(3)[:, None, None])
    task = parse_task(spec)
    normal = build_alignment_inputs(task, reference, observed)
    shifted = build_alignment_inputs(task, shifted_reference, shifted_observed)
    torch.manual_seed(20)
    model = AlignmentModel()
    torch.testing.assert_close(model(normal), model(shifted), atol=2e-6, rtol=1e-5)
    assert propose_alignment(model, normal)[0].mapping.hash == propose_alignment(model, shifted)[0].mapping.hash
    assert normal.protein.edges.shape[1] <= 10 * 8 + 18


def test_attention_reacts_to_same_protein_region_switch_with_task_blind_control(data):
    reference, observed, spec = data
    inputs = build_alignment_inputs(parse_task(spec), reference, observed)
    alternate = dict(spec, observable=dict(spec["observable"], a="A:18:CA"))
    switched = build_alignment_inputs(parse_task(alternate), reference, observed, inputs.candidates)
    torch.manual_seed(21)
    model = AlignmentModel()
    assert not torch.allclose(model(inputs), model(switched))
    blind = AlignmentModel(mode="blind")
    torch.testing.assert_close(blind(inputs), blind(switched))


def test_hard_proposal_reports_replayable_named_operands(data):
    reference, observed, spec = data
    inputs = build_alignment_inputs(parse_task(spec), reference, observed, retained_frames=3)
    choices = propose_alignment(AlignmentModel(), inputs, limit=3)
    assert len(choices) == len({c.mapping.hash for c in choices}) == 3
    for choice in choices:
        assert choice.operand_atoms
        assert all(address[0] == "A" for group in choice.operand_atoms for address in group)
        assert len(choice.binding_sha256) == 64
        assert choice.mapping.project(observed).shape == (3, 1)
        assert inputs.task.budget.allows(choice.mapping, .2)
    direct = direct_ast_mapping(inputs)
    assert direct.operand_atoms == ((("A", 11, "CA"),), (("A", 15, "CA"),))
    assert np.isclose(direct.mapping.project(reference)[0, 0], np.round(
        np.linalg.norm(reference.xyz_nm[0, 4] - reference.xyz_nm[0, 16]), 3))


def test_hard_proposal_cannot_use_retention_over_budget(data):
    reference, observed, spec = data
    limited = dict(spec, budget={"max_history_ns": .1})
    inputs = build_alignment_inputs(parse_task(limited), reference, observed, retained_frames=3)
    assert propose_alignment(AlignmentModel(), inputs) == ()
    with pytest.raises(ValueError, match="budget"):
        direct_ast_mapping(inputs)


def test_compiling_a_task_suite_shares_the_bounded_protein_features(data):
    from prism.v3.alignment_inputs import build_alignment_suite

    reference, observed, spec = data
    limited = dict(spec, budget={"max_history_ns": .1})
    first, second = build_alignment_suite((parse_task(spec), parse_task(limited)), reference, observed,
                                          retained_frames=3)
    assert first.protein is second.protein
    assert first.eligible.all()
    assert not second.eligible.any()


def test_compound_ast_keeps_clause_structure_and_disjoint_named_bindings(data):
    reference, observed, spec = data
    right = dict(spec, observable=dict(spec["observable"], a="A:14:CA", b="A:18:CA"))
    task = parse_task({"prediction": {"type": "and", "children": [spec, right]}, "protocol": spec["protocol"]})
    inputs = build_alignment_inputs(task, reference, observed)
    clauses = [token for token in inputs.tokens if token.kind == "prediction:first_passage"]
    assert [(token.role, token.leaf) for token in clauses] == [("clause_0", 0), ("clause_1", 1)]
    assert clauses[0].parent == clauses[1].parent
    assert inputs.tokens[clauses[0].parent].kind == "prediction:and"
    assert direct_ast_mapping(inputs).operand_atoms == ((("A", 11, "CA"),), (("A", 15, "CA"),),
                                                       (("A", 14, "CA"),), (("A", 18, "CA"),))
    assert torch.isfinite(AlignmentModel()(inputs)).all()
