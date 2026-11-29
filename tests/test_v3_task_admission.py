import numpy as np
import pytest

from prism.v3 import task_admission as ta


def contract(**kw):
    base = dict(min_clusters=4, min_event_clusters=2, n_boot=400)
    base.update(kw)
    return ta.Contract(**base)


def clusters(n_clusters, per):
    return np.repeat([f"c{i}" for i in range(n_clusters)], per)


def test_contract_rejects_invalid_fields_and_hash_is_stable():
    with pytest.raises(ValueError):
        ta.Contract(gain_margin=0.0)
    with pytest.raises(ValueError):
        ta.Contract(retention_floor=1.5)
    assert ta.Contract().digest() == ta.Contract().digest()
    assert ta.Contract().digest() != ta.Contract(gain_margin=0.02).digest()


def test_cluster_means_weight_clusters_equally_and_drop_nonfinite():
    names, means = ta.cluster_means([1., 1., 1., 5., np.nan], ["a", "a", "a", "b", "b"])
    assert list(names) == ["a", "b"]
    assert np.allclose(means, [1., 5.])
    with pytest.raises(ValueError):
        ta.cluster_means([1., 2.], ["a"])


def test_interval_uses_clusters_not_windows():
    # 3 clusters with 1 window each and 1 cluster with 1000 windows: window pooling would be dominated by the big one.
    values = np.concatenate([[0.], [0.], [0.], np.ones(1000)])
    group = np.concatenate([["a"], ["b"], ["c"], np.repeat("d", 1000)])
    mean, low, high, n = ta.cluster_interval(values, group, contract())
    assert n == 4 and mean == pytest.approx(0.25) and low <= mean <= high


def test_interval_with_one_cluster_is_undefined():
    mean, low, high, n = ta.cluster_interval([1., 2.], ["a", "a"], contract())
    assert n == 1 and np.isnan(mean) and np.isnan(low)


def test_budget_gate_counts_queries_over_budget():
    assert ta.gate_budget([8, 16, 40, 40], 32) == 0.5
    with pytest.raises(ValueError):
        ta.gate_budget([], 32)
    with pytest.raises(ValueError):
        ta.gate_budget([8], 0)


def test_gap_gate_passes_only_when_lower_bound_clears_margin():
    group = clusters(8, 5)
    c = contract()
    wide = ta.gate_gap(np.full(40, 0.30), np.full(40, 0.20), group, c)
    tiny = ta.gate_gap(np.full(40, 0.205), np.full(40, 0.20), group, c)
    assert wide["passed"] and not tiny["passed"]


def test_gain_gate_requires_improvement_in_lower_is_better_risk():
    group = clusters(8, 5)
    c = contract()
    better = ta.gate_gain(np.full(40, 0.20), np.full(40, 0.15), group, c)
    worse = ta.gate_gain(np.full(40, 0.20), np.full(40, 0.25), group, c)
    assert better["passed"] and not worse["passed"]


def test_retention_ratio_and_degenerate_cases():
    group = clusters(6, 4)
    c = contract()
    kept = ta.gate_retention(np.full(24, 0.10), np.full(24, 0.08), group, c)
    lost = ta.gate_retention(np.full(24, 0.10), np.full(24, 0.01), group, c)
    none = ta.gate_retention(np.zeros(24), np.full(24, 0.05), group, c)
    assert kept["passed"] and kept["ratio"] == pytest.approx(0.8)
    assert not lost["passed"]
    assert not none["passed"] and np.isnan(none["ratio"])


def test_region_gate_separates_structure_gain_from_region_choice():
    group = clusters(8, 5)
    c = contract()
    # wrong-region layout is as good as the searched one: structure explains the gain
    structural = ta.gate_region(np.full(40, 0.152), np.full(40, 0.150), group, c)
    selective = ta.gate_region(np.full(40, 0.170), np.full(40, 0.150), group, c)
    assert not structural["passed"] and selective["passed"]
    with pytest.raises(ValueError):
        ta.Contract(region_margin=0.0)


def _gates(c, **over):
    gates = dict(contract=c, budget=0.5, gap=dict(passed=True), gain=dict(passed=True),
                 region=dict(passed=True), retention=dict(passed=True))
    gates.update(over)
    return gates


@pytest.mark.parametrize("over, status", [
    ({}, ta.ADMIT),
    (dict(region=dict(passed=False)), ta.NOT_SELECTIVE),
    (dict(region=None), ta.INSUFFICIENT),
    (dict(budget=0.0), ta.REJECT),
    (dict(gap=dict(passed=False)), ta.REJECT),
    (dict(gain=dict(passed=False)), ta.REJECT),
    (dict(retention=dict(passed=False)), ta.ENGINE_LIMITED),
    (dict(gap=None), ta.INSUFFICIENT),
    (dict(retention=None), ta.INSUFFICIENT),
    (dict(budget=None), ta.INSUFFICIENT),
    # a measured failure decides even when other gates were not run
    (dict(budget=None, gap=None, retention=None, region=dict(passed=False)), ta.NOT_SELECTIVE),
    (dict(budget=None, gap=None, retention=None), ta.INSUFFICIENT),
    (dict(gap=None, gain=dict(passed=False)), ta.REJECT),
])
def test_decide_status_paths(over, status):
    c = contract()
    assert ta.decide(dict(clusters=10, event_clusters=5), _gates(c, **over))[0] == status


def test_low_coverage_is_insufficient_even_if_all_gates_pass():
    c = contract()
    assert ta.decide(dict(clusters=3, event_clusters=5), _gates(c))[0] == ta.INSUFFICIENT
    assert ta.decide(dict(clusters=10, event_clusters=1), _gates(c))[0] == ta.INSUFFICIENT
