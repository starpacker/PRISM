from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v2_benchmark_atlas_space_time as bench


def test_temporal_budget_matches_joint_target_plus_span():
    assert bench.HALF_LIVES["T02"] == (.25, 1.)
    assert bench.HALF_LIVES["T04"] == bench.HALF_LIVES["T11"] == (.25,.5,1.)
    for family in bench.HALF_LIVES:
        d = 2 if family == "T02" else 1
        assert d*(1+len(bench.HALF_LIVES[family])) == 2*(d+1)


def test_gate_uses_temporal_prefix_information_and_declared_history():
    rng = np.random.default_rng(9)
    task = SimpleNamespace(observable=SimpleNamespace(op="torsion"),
        protocol=SimpleNamespace(history_frames=21,stride_ns=.1),prediction=SimpleNamespace(direction=None))
    query = SimpleNamespace(task=task,family="T02")
    target = rng.normal(size=(2,21,2))
    span = rng.normal(size=(2,21,1))
    _, before = bench.gate_features(query,target,span)
    changed = target.copy()
    changed[:,5:15] += .8
    _, after = bench.gate_features(query,changed,span)
    assert np.any(before!=after)
    with pytest.raises(ValueError, match="legal prefix"):
        bench.gate_features(query,target[:,:20],span[:,:20])
