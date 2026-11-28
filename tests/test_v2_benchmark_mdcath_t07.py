import importlib.util

import h5py
import numpy as np
import pytest


def test_local_dssp_coverage_entrypoint_exists():
    assert importlib.util.find_spec("scripts.v2_benchmark_mdcath_t07") is not None


def test_static_segments_follow_chain_breaks_and_interleave_region_types():
    from scripts.v2_benchmark_mdcath_t07 import select_regions

    codes = np.array(list("HHHHHHEEEHHHHHEEEE"))
    chains = np.array([0] * 3 + [1] * 15)
    picked = select_regions(codes, chains)
    assert [(r["code"], r["residues"]) for r in picked] == [
        ("H", [9, 10, 11, 12, 13]),
        ("E", [14, 15, 16, 17]),
        ("H", [0, 1, 2]),
        ("E", [6, 7, 8]),
    ]
    assert [r["heldout_query"] for r in picked] == [False, False, False, True]


def test_regional_dssp_uses_static_class_and_registered_origin_dwell():
    from scripts.v2_benchmark_mdcath_t07 import event_labels, regional_loss

    dssp = np.array(
        [list(row) for row in ["HHHH", "GHII", "HHHH", "HHHC", "HHHB", "HHCE", "HHHH", "HHHH"]],
        dtype="S1",
    )
    region = {"code": "H", "residues": [0, 1, 2, 3]}
    loss = regional_loss(dssp, region)
    np.testing.assert_allclose(loss, [0, 0, 0, 0.25, 0.25, 0.5, 0, 0])
    labels = event_labels(loss, [2, 3, 6], horizon=4)
    assert labels == {
        "eligible_origins": [2],
        "positive_onset_frames": [[2, 3]],
        "initial_event_state": 1,
        "incomplete_future": 1,
    }


def test_coverage_de_duplicates_the_same_episode_across_overlapping_origins():
    from scripts.v2_benchmark_mdcath_t07 import summarize

    trace = {
        "track": "train", "cluster": "c", "system": "d", "temperature_k": 320, "replica": 0,
        "queries": [
            {"query": "H0-3", "code": "H", "eligible_origins": [2, 6], "candidate_origins": 2,
             "positive_onset_frames": [[2, 9], [6, 9]], "initial_event_state": 0, "incomplete_future": 0},
        ],
    }
    row = summarize([trace])["train:320:all"]
    assert row["positive_query_windows"] == 2
    assert row["distinct_region_episodes"] == 1
    assert row["positive_replicas"] == 1
    assert row["positive_clusters"] == 1


def test_native_variable_length_ASCII_matches_legacy_dssp_labels(tmp_path):
    from scripts.v2_benchmark_mdcath_t07 import read_native_dssp, regional_loss

    path = tmp_path / "native.h5"
    with h5py.File(path, "w") as file:
        native = file.create_dataset("dssp", shape=(3, 3), dtype=h5py.string_dtype("ascii"))
        native[...] = [[b"H", b"G", b"I"], [b"H", b" ", b"E"], [b"X", b"H", b"H"]]
        assert native.dtype.kind == "O"
        result = read_native_dssp(native, 2)
        region = {"code": "H", "residues": [0, 1, 2]}
        np.testing.assert_array_equal(regional_loss(result, region), regional_loss(native[:2], region))
        assert result.nbytes == 6
        with pytest.raises(ValueError, match="DSSP"):
            read_native_dssp(native, 3)
