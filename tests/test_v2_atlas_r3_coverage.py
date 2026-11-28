from pathlib import Path
import json

import pytest

from scripts.v2_benchmark_atlas_r3_coverage import third_replicas


def _cohort(root):
    system = "example_A"
    common = dict(system=system, cluster="ATLAS:example_A", seq_hash="original",
                  pdb=f"{system}/{system}.pdb", pdb_sha256="static", queries=[{"task": {"id": "fixed"}}])
    (root / system).mkdir()
    for i in (1, 2, 3):
        (root / system / f"{system}_prod_R{i}_fit.xtc").write_bytes(bytes([i]))
    return [dict(common, replica=i, track=track, xtc=f"{system}/{system}_prod_R{i}_fit.xtc")
            for i, track in ((1, "train"), (2, "validation_replica"))]


def test_r3_freeze_reuses_task_and_preserves_training_replicas(tmp_path):
    old = _cohort(tmp_path)
    rows = third_replicas(tmp_path, old, historical_tests=set())

    assert len(rows) == 1
    assert rows[0]["replica"] == 3 and rows[0]["track"] == "validation_replica_3"
    assert rows[0]["queries"] == old[0]["queries"]
    assert rows[0]["xtc_stat"]["size"] == 1 and Path(rows[0]["xtc"]).name.endswith("R3_fit.xtc")
    assert old[0]["replica"] == 1 and old[1]["replica"] == 2


def test_r3_cannot_alias_either_replica_or_touch_a_historical_test_cluster(tmp_path):
    old = _cohort(tmp_path)
    with pytest.raises(ValueError, match="historical test"):
        third_replicas(tmp_path, old, historical_tests={old[0]["cluster"]})
    path = tmp_path / old[0]["xtc"].replace("R1_fit", "R3_fit")
    path.unlink()
    path.hardlink_to(tmp_path / old[1]["xtc"])
    with pytest.raises(ValueError, match="aliases"):
        third_replicas(tmp_path, old, historical_tests=set())


def test_r3_evaluation_rejects_a_different_model_after_the_registry_is_frozen(tmp_path):
    from scripts.v2_benchmark_atlas_r3_scores import load_registry

    registry = tmp_path / "registry"
    registry.with_suffix(".config.json").write_text(json.dumps({
        "schema": "prism-atlas-r3-projector-v1", "model_checkpoint": {"model": "original"},
    }))

    with pytest.raises(ValueError, match="frozen checkpoint"):
        load_registry(registry, {"model": "changed"})
