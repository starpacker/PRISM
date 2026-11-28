import importlib.util

import pytest


def test_extension_entrypoint_exists():
    assert importlib.util.find_spec("scripts.v2_benchmark_task_coverage_v2") is not None


def test_extension_ranks_only_canonical_train_clusters_with_stable_representatives():
    from scripts.v2_benchmark_task_coverage_v2 import ranked_train_clusters

    def row(cluster, system, *, split="train", size=80, dataset="ATLAS"):
        return {"split": split, "n_residues": size, "dataset": dataset, "system": system, "cluster": cluster}

    rows = [
        row("a", "s3"), row("c", "s2"), row("a", "s1"),
        row("b", "known"), row("test", "t", split="test"),
        row("short", "short", size=30), row("foreign", "x", dataset="mdCATH"),
    ]
    groups = ranked_train_clusters(rows, {"b"}, 77)
    assert groups == ranked_train_clusters(list(reversed(rows)), {"b"}, 77)
    assert groups == [("a", [rows[2], rows[0]]), ("c", [rows[1]])]


def test_cached_case_enforces_query_labels_and_coordinate_origin():
    from scripts.v2_benchmark_task_coverage_v2 import validate_reused_row

    case = {
        "system": "s", "cluster": "c", "replica": 2, "track": "validation_replica",
        "xtc": "sample.xtc", "queries": [
            {"family": "T04", "kind": "formation", "metric": "event_brier", "task": {"id": "event"}},
        ],
    }
    row = {
        "system": "s", "cluster": "c", "replica": 2, "track": "validation_replica",
        "source_file": "sample.xtc", "sampled_frames": 1001, "queries": [
            {"family": "T04", "kind": "formation", "metric": "event_brier", "task_id": "event",
             "candidate_windows": 14, "risk_windows": [
                 {"start": 20, "event_lead": 49}, {"start": 91, "event_lead": None},
             ]},
        ],
    }
    validate_reused_row(case, row)
    bad_origin = {**row, "replica": 3}
    with pytest.raises(ValueError, match="source"):
        validate_reused_row(case, bad_origin)
    row["queries"][0]["risk_windows"][0]["event_lead"] = 50
    with pytest.raises(ValueError, match="event"):
        validate_reused_row(case, row)
