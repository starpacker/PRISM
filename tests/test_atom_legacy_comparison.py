import numpy as np
import pytest


def test_pairing_averages_within_each_cluster_before_the_interval():
    from scripts.atom_legacy_comparison import paired
    # First cluster has two times, different seed IDs, and 3x the gain of cluster 2.
    rows = [dict(cluster=c,protein=c,time=t,task=0,method="context",aligned=a,legacy=b)
            for c,t,a,b in [("first",2,.2,.5),("first",36,.4,.7),("second",2,.4,.5)]]
    both = paired(rows)
    assert both["clusters"] == 2 and both["cases"] == 3
    assert np.isclose(both["legacy_minus_aligned"],.2)
    assert np.allclose(both["ci95"],[.1,.3])


def test_refuses_evaluation_without_completed_freeze_and_atom_evaluation(tmp_path):
    from scripts.atom_legacy_comparison import validate_atom_run
    with pytest.raises(RuntimeError, match="requires"):
        validate_atom_run(tmp_path,tmp_path)


def test_legacy_target_uses_complete_future_and_excludes_prevalent_instability():
    from scripts.atom_legacy_comparison import verified_target
    y=np.zeros((19,4))
    y[-3:,3]=.25
    assert verified_target(y,2,3,1.0)
    with pytest.raises(ValueError,match="target"):
        verified_target(y,2,3,0.)
    y[2,3]=.25
    with pytest.raises(ValueError,match="eligible"):
        verified_target(y,2,3,1.)


def test_training_cost_tracks_selected_rich_fit(tmp_path):
    import json
    from scripts.atom_legacy_comparison import aligned_cost
    (tmp_path/"rich").mkdir()
    (tmp_path/"selection.json").write_text(json.dumps({"aligned":{"chosen":"rich"}}))
    for folder,seconds,steps in [(tmp_path,1.5,1200),(tmp_path/"rich",4.5,1800)]:
        (folder/"aligned_44.json").write_text(json.dumps({"seconds":seconds,"updates":steps}))
    result = aligned_cost(tmp_path,[44])
    assert result["selected_family"] == "rich"
    assert result["family_by_seed"]["rich"][44] == {"seconds":4.5,"updates":1800}
    assert result["all_aligned_candidates_seconds"] == 6.0
