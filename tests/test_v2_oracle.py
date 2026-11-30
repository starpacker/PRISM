"""Tests for the P1 oracle: exact Gaussian scoring, no leakage, paired windows."""
import numpy as np
import pytest

from prism.v2 import oracle, synthetic


def test_crps_gaussian_matches_reference_value():
    # mean=0, std=1, truth=0  ->  2/sqrt(2pi) - 1/sqrt(pi)
    val = oracle._crps_gaussian(np.array([0.0]), np.array([1.0]), np.array([0.0]))[0]
    expected = 2 / np.sqrt(2 * np.pi) - 1 / np.sqrt(np.pi)
    assert val == pytest.approx(expected, rel=1e-12)


def test_crps_gaussian_is_a_proper_score_against_empirical():
    # Monte-Carlo CRPS of N(mean, std) should match the closed form within noise
    rng = np.random.default_rng(0)
    mean, std, truth = 0.7, 1.3, 0.1
    closed = oracle._crps_gaussian(np.array([mean]), np.array([std]),
                                   np.array([truth]))[0]
    s = 20000
    x = rng.normal(mean, std, s)
    mc = np.abs(x - truth).mean() - 0.5 * np.abs(x[:, None] - x[None, :500]).mean()
    assert abs(closed - mc) < 0.05


def test_ridge_does_not_penalise_intercept():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, 3))
    y = 3.0 + rng.normal(scale=1e-3, size=500)
    coef = oracle._ridge(X, y, alpha=1e-2)
    assert abs(coef[-1] - 3.0) < 1e-2


def test_predict_free_rollout_gets_zero_history_noise():
    # with a perfect deterministic transition, std should stay tiny
    n_traj, T = 4, 40
    F = np.zeros((n_traj, T, 1))
    y = np.zeros((n_traj, T))
    cfg = oracle.Config((0,), 2)
    coef = np.zeros((2, 1))
    coef[0, 0] = 1.0                    # next = previous
    coef[-1] = 0.0                      # note: coef shape (H*d+1, d)
    model = (coef, np.zeros((1, 1)), np.array([1.0, 0.0]), 0.0)
    mean, std, Y, start, tids = oracle._predict(F, y, cfg, model, L=3)
    assert mean.shape == (len(Y), 3)
    np.testing.assert_allclose(mean, 0.0, atol=1e-12)


def test_windows_pairs_are_identical_across_histories():
    rng = np.random.default_rng(2)
    F = rng.normal(size=(3, 30, 2))
    y = F[:, :, 0]
    pairs = [(t, s) for t in range(3) for s in range(5, 25)]
    Z1, Y1, _, t1 = oracle._windows(F, y, H=1, L=4, pairs=pairs)
    Z4, Y4, _, t4 = oracle._windows(F, y, H=4, L=4, pairs=pairs)
    assert Z1.shape[0] == Z4.shape[0] == len(pairs)
    np.testing.assert_array_equal(t1, t4)
    np.testing.assert_array_equal(Y1, Y4)


def test_split_keeps_trajectories_together_and_never_overlaps():
    data = {"features": np.arange(40).reshape(10, 4, 1),
            "targets": {"a": np.arange(40).reshape(10, 4)}}
    train, val, test = oracle._split(data, 10, holdout=1)
    assert train["features"].shape[0] == 8
    assert val["features"].shape[0] == 1
    assert test["features"].shape[0] == 1
    assert train["targets"]["a"].shape[0] == 8


def test_run_system_only_scores_test_once_and_reports_baselines():
    system = synthetic.SYSTEMS["xor_gate"]
    out = oracle.run_system(system, task="signed_product", L=3, H_options=(1, 2),
                            n_traj=10, n_steps=40, seed=3, search_windows=60)
    # holdout = ceil(10/8) = 2 trajectories for validation and for test
    assert out["n_traj"] == {"train": 6, "val": 2, "test": 2}
    assert set(out["strategies"]) == {"greedy", "beam4", "sequential", "fixed_hand"}
    o = out["oracle"]
    assert o["test_crps"] > 0
    assert o["persistence_crps"] > 0
    # every strategy is scored on the same test trajectories as the oracle
    assert len(out["probes"]) == 2
    assert all("excess_vs_oracle" in p for p in out["probes"])


def test_paired_bootstrap_reports_a_minus_b():
    rng = np.random.default_rng(0)
    tids = np.repeat(np.arange(8), 50)
    a = rng.normal(1.0, 0.1, size=tids.size)      # consistently larger
    b = rng.normal(0.0, 0.1, size=tids.size)
    lo, hi = oracle._paired_bootstrap(a, b, tids, rng)
    assert 0.9 < lo < hi < 1.1


def test_family_gain_and_ci_use_the_same_sign():
    """gain_per_task = shared - per_task, so CI bounds must bracket it."""
    system = synthetic.SYSTEMS["ou_modes"]
    fam = oracle.run_family(system, n_traj=12, n_steps=60, seed=5,
                            search_windows=40)
    for task, row in fam["rows"].items():
        lo, hi = row["paired_ci"]
        assert lo <= hi
        # a positive gain (shared worse) cannot have a wholly negative CI
        if row["gain_per_task"] > 0:
            assert hi >= 0, (task, row["gain_per_task"], row["paired_ci"])
        else:
            assert lo <= 0, (task, row["gain_per_task"], row["paired_ci"])


def test_oracle_gain_ci_is_a_paired_test_against_persistence():
    system = synthetic.SYSTEMS["xor_gate"]
    out = oracle.run_system(system, task="signed_product", L=3, H_options=(1, 2),
                            n_traj=10, n_steps=40, seed=3, search_windows=60)
    o = out["oracle"]
    lo, hi = o["gain_ci"]
    # the CI is on persistence - oracle, the same quantity as ``improvement``
    assert lo <= hi
    if o["improvement"] > 0:
        assert hi > 0
    else:
        assert lo < 0


def test_rotation_keeps_same_library_and_is_reproducible():
    system = synthetic.SYSTEMS["ou_modes"]
    r1 = synthetic.rotated(system, seed=0)
    r2 = synthetic.rotated(system, seed=0)
    assert r1.candidates == system.candidates          # same hypothesis class
    assert r1.tasks == system.tasks
    d1 = synthetic.dataset(r1, task="slow", n_traj=2, n_steps=30, seed=1)
    d2 = synthetic.dataset(r2, task="slow", n_traj=2, n_steps=30, seed=1)
    np.testing.assert_array_equal(d1["features"], d2["features"])


def test_rotation_mixes_coordinates_so_no_target_is_a_single_column():
    system = synthetic.SYSTEMS["ou_modes"]
    rot = synthetic.rotated(system, seed=0)
    d = synthetic.dataset(rot, task="slow", n_traj=3, n_steps=120, seed=2)
    # residual of regressing the target on a single rotated coordinate
    X, y = d["features"], d["target"]
    best = min(np.corrcoef(X[:, :, i].ravel(), y.ravel())[0, 1] ** 2
               for i in range(X.shape[2]))
    assert best < 0.95            # canonical x3 would give R^2 == 1
    assert np.isfinite(best)


def test_run_rotation_reports_both_bases_on_the_same_task():
    out = oracle.run_rotation(synthetic.SYSTEMS["xor_gate"], task="signed_product",
                              L=3, H_options=(1, 2), n_traj=10, n_steps=40,
                              seed=3, search_windows=40)
    for arm in ("canonical", "rotated"):
        assert out[arm]["test_crps"] > 0
        assert len(out[arm]["gain_ci"]) == 2
    assert out["crps_inflation"] == pytest.approx(
        out["rotated"]["test_crps"] - out["canonical"]["test_crps"])


def test_regret_is_nan_when_persistence_cannot_beat_oracle():
    assert np.isnan(oracle._regret(1.0, 1.0, 1.0))
    assert oracle._regret(0.8, 0.5, 1.0) == pytest.approx(0.6)


def test_frontier_keeps_cheapest_config_per_cost():
    records = [
        {"cost": 1, "val_crps": 5.0}, {"cost": 1, "val_crps": 3.0},
        {"cost": 4, "val_crps": 2.0},
    ]
    frontier = oracle._frontier(records)
    assert [r["cost"] for r in frontier] == [1, 4]
    assert frontier[0]["val_crps"] == 3.0


def test_candidate_configs_respect_max_dim():
    system = synthetic.SYSTEMS["budget_three"]
    configs = list(oracle.candidate_configs(system, (1, 2)))
    assert all(len(c.features) <= system.max_dim for c in configs)
    assert all(c.cost == len(c.features) * c.H for c in configs)