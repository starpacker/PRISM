import numpy as np
import pytest

from scripts import v2_benchmark_atlas_foldwise_t11 as bench


def test_complement_uses_only_listed_training_domains_and_preserves_registration_order():
    def chunk(system, origin):
        row = dict(track="train", replica=1, system=system, cluster=system, query="T11", origin=origin)
        return [row], np.ones((1, 21, 1))*origin, np.ones((1, 50, 1))*origin

    packed = {"g2":chunk("g2", 50), "g3":chunk("g3", 75), "g1":chunk("g1", 25)}
    rows, x, y = bench.training_subset(packed, {"g1", "g2"})
    assert [r["cluster"] for r in rows] == ["g2","g1"]
    assert x[:,0,0].tolist() == y[:,0,0].tolist() == [50., 25.]
    with pytest.raises(ValueError, match="duplicate or held-out"):
        bench.training_subset({"g1":chunk("g2", 11)}, {"g1"})


def test_absent_outcome_class_retains_stable_warm_kernel_and_records_zero_fraction():
    state = dict(observed_frames=21, decay=.5, persistent_scalars=2, spectral_radius=.8,
                 training_windows=200, mean=[0.], scale=[1.], coef=[[0.],[.8],[0.]], noise=[[.1]])
    rows = [dict(event_lead=None, cluster="g1"), dict(event_lead=None, cluster="g2")]
    bound, evidence = bench.corrected_routes({"gyration:target":state}, rows, np.ones((2,21,1)), np.ones((2,50,1)))
    assert evidence["fraction"] == 0. and evidence["event_windows"] == 0
    assert len(evidence["stability"]) == 1
    assert evidence["fallback"] and bound["gyration:target"]["coef"] == state["coef"]
