from pathlib import Path
import shutil

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def protocols():
    from prism.v2.benchmark_protocols import load_protocols

    return {protocol["id"]: protocol for protocol in load_protocols(ROOT)}


def test_opened_evaluation_tracks_keep_original_replicas_and_roles(protocols):
    atlas = protocols["atlas-t01-p2"]
    assert atlas["dataset"] == "ATLAS"
    assert atlas["observed_history_ns"] == 2
    assert atlas["retained_history_frames"] == [21]
    assert atlas["window_grid"] == {"first_end_frame": 20, "spacing_frames": 71}
    assert len(atlas["tracks"]["test_unseen"]["replicas"]) == 18
    assert atlas["tracks"]["test_unseen"]["status"] == "historical_test"
    assert atlas["tracks"]["test_seen"]["status"] == "historical_test"
    assert {item["replica"] for item in atlas["tracks"]["validation_seen"]["replicas"]} == {2}
    assert {item["temperature_k"] for item in atlas["tracks"]["train"]["replicas"]} == {300}

    coarse = protocols["mdcath-t01-p4"]
    assert coarse["window_grid"] == {
        "first_end_frame": 16, "spacing_frames": 27, "source_frames": 251,
    }
    assert coarse["retained_history_frames"] == [1, 2, 4, 8, 16]
    assert coarse["tracks"]["test_413"]["status"] == "historical_test"
    assert len(coarse["tracks"]["test_413"]["replicas"]) == 8
    assert {item["temperature_k"] for item in coarse["tracks"]["test_413"]["replicas"]} == {413}
    assert {item["replica"] for item in coarse["tracks"]["test_413"]["replicas"]} == {0}


def test_event_tracks_use_training_scale_and_distinct_evaluable_leads(protocols):
    atlas = protocols["atlas-t11-expanded-dev"]
    assert set(atlas["tracks"]) == {"train", "validation_unseen"}
    assert len(atlas["tracks"]["train"]["replicas"]) == 6
    assert len(atlas["tracks"]["validation_unseen"]["replicas"]) == 48
    assert atlas["event"]["training_scale_nm"] == 0.3135522476887498
    assert atlas["event"]["dwell_frames"] == 2
    assert atlas["metric"]["lead_count"] == 49
    assert atlas["stride_ns"] == 0.1

    mdcath = protocols["mdcath-t11-p3"]
    assert set(mdcath["tracks"]) == {"train", "validation"}
    assert len(mdcath["tracks"]["train"]["replicas"]) == 290
    assert len(mdcath["tracks"]["validation"]["replicas"]) == 99
    assert mdcath["tracks"]["validation"]["status"] == "development"
    assert mdcath["event"]["training_scale_nm"] == 0.30806720155435624
    assert mdcath["event"]["dwell_frames"] == 2
    assert mdcath["metric"]["lead_count"] == 9
    assert mdcath["stride_ns"] == 1
    assert mdcath["event"]["query_count"] == 1


def test_config_change_does_not_get_silently_rehashed(tmp_path, protocols):
    from prism.v2.benchmark_protocols import load_protocols

    for protocol in protocols.values():
        for relative in protocol["sources"]:
            if relative == protocol["raw_path"]:
                continue
            dest = tmp_path / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, dest)
    config = tmp_path / "results/v2/p2/atlas_t01_pilot_config.json"
    config.write_text(config.read_text().replace('"history_frames": 21', '"history_frames": 20'))
    with pytest.raises(ValueError, match="changed historical source"):
        load_protocols(tmp_path)


def test_archived_scores_preserve_real_queries_and_cdf(protocols):
    from prism.v2.benchmark_protocols import iter_reference_scores

    atlas = next(iter_reference_scores(ROOT, protocols["atlas-t01-p2"]))
    assert (atlas["start"], atlas["replica"], atlas["query"]) == (20, 2, 0)
    assert atlas["score"] == pytest.approx(0.0669714009604652)
    assert "cdf" not in atlas

    coarse = next(iter_reference_scores(ROOT, protocols["mdcath-t01-p4"]))
    assert (coarse["start"], coarse["replica"], coarse["system"]) == (16, 0, "3pmsA01")
    assert coarse["score"] == pytest.approx(0.15167808599622906)
    assert "cdf" not in coarse

    event = next(iter_reference_scores(ROOT, protocols["mdcath-t11-p3"]))
    assert (event["start"], event["replica"], event["query"]) == (70, 0, 0)
    assert event["context_id"] == 0
    assert event["score"] == pytest.approx(0.3602430555555556)
    assert len(event["cdf"]) == len(event["truth"]) == 9
