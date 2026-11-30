"""Tests for the v2 task DSL (design v2.0 §2): static, typed, budgeted."""
import pytest

from prism.v2 import taskspec as ts

PATH_TASK = """
observable:
  op: distance
  a: "A:1:CA"
  b: "A:40:CA"
prediction:
  type: path
  horizon_ns: 20
  unit: nm
protocol:
  observed_history_ns: 5
  stride_ns: 0.1
budget:
  max_dim: 4
  max_history_ns: 5
  max_program_nodes: 16
"""


def test_path_task_parses_with_correct_frame_counts():
    task = ts.parse_task(PATH_TASK, task_id="T01")
    assert task.id == "T01"
    assert task.observable.unit == "nm"
    assert task.horizon_frames == 200
    assert task.protocol.history_frames == 51
    assert isinstance(task.hash, str) and len(task.hash) == 64


def test_mismatched_units_are_rejected():
    bad = PATH_TASK.replace("unit: nm", "unit: rad")
    with pytest.raises(ValueError):
        ts.parse_task(bad)


def test_first_passage_requires_threshold_direction_and_dwell():
    base = {
        "observable": {"op": "distance", "a": "A:1:CA", "b": "A:40:CA"},
        "prediction": {"type": "first_passage", "horizon_ns": 10, "unit": "nm"},
    }
    with pytest.raises(ValueError):
        ts.parse_task(base)                       # no threshold/direction
    ok = ts.parse_task({**base, "prediction": {
        "type": "first_passage", "horizon_ns": 10, "unit": "nm",
        "threshold": 0.5, "direction": "below", "dwell_ns": 0.5}})
    assert ok.dwell_frames == 5


def test_first_passage_needs_positive_dwell():
    with pytest.raises(ValueError):
        ts.Prediction("first_passage", 10.0, threshold=1.0, direction="above")


def test_unknown_prediction_type_is_rejected():
    with pytest.raises(ValueError):
        ts.Prediction("teleport", 1.0)


def test_budget_allows_only_within_limits():
    task = ts.parse_task(PATH_TASK)
    mapping = __import__("prism.v2.operators", fromlist=["x"]).MappingSpec(
        (__import__("prism.v2.operators", fromlist=["x"]).Variable(
            "d", task.observable),))
    assert task.budget.allows(mapping, 5.0)
    assert not task.budget.allows(mapping, 6.0)


def test_observable_exceeding_program_nodes_is_rejected():
    text = PATH_TASK.replace("max_program_nodes: 16", "max_program_nodes: 1")
    with pytest.raises(ValueError):
        ts.parse_task(text)


def test_hash_is_canonical_across_equivalent_parses():
    a = ts.parse_task(PATH_TASK)
    b = ts.parse_task(PATH_TASK.replace("horizon_ns: 20", "horizon_ns: 20.0"))
    assert a.hash == b.hash


def test_missing_required_keys_are_reported():
    with pytest.raises(ValueError):
        ts.parse_task({"prediction": {"type": "path", "horizon_ns": 1}})


def test_condition_extra_fields_must_be_numeric():
    with pytest.raises(ValueError):
        ts.parse_task(PATH_TASK + "\ncondition:\n  salt: high\n")