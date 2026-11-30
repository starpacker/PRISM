"""Tests for the P2 shared dynamics, readout, rollout and closure probe."""
import numpy as np
import pytest

from prism.v2 import dynamics


def _ou_series(rng, n, d, rate=0.9):
    x = np.empty((n, d))
    x[0] = rng.normal(size=d)
    for t in range(1, n):
        x[t] = rate * x[t - 1] + rng.normal(scale=np.sqrt(1 - rate ** 2), size=d)
    return x


def _histories(series, H, L=1):
    hist, fut = dynamics.make_windows(series, H, L)
    return hist, fut


def test_make_windows_shapes_and_no_leak():
    s = np.arange(20, dtype=float)[:, None]
    hist, fut = dynamics.make_windows(s, H=3, L=2)
    assert hist.shape == (16, 3, 1)
    assert fut.shape == (16, 2, 1)
    # the future window starts exactly where the history ends
    np.testing.assert_array_equal(hist[0, :, 0], [0, 1, 2])
    np.testing.assert_array_equal(fut[0, :, 0], [3, 4])
    np.testing.assert_array_equal(hist[-1, :, 0], [15, 16, 17])
    np.testing.assert_array_equal(fut[-1, :, 0], [18, 19])


def test_make_windows_rejects_short_series():
    with pytest.raises(ValueError):
        dynamics.make_windows(np.zeros((4, 1)), H=3, L=2)


def _var_series(rng, n, A, noise=0.5):
    d = A.shape[0]
    x = np.empty((n, d))
    x[0] = rng.normal(size=d)
    for t in range(1, n):
        x[t] = A @ x[t - 1] + rng.normal(scale=noise, size=d)
    return x


def test_token_dynamics_recovers_a_known_linear_map():
    rng = np.random.default_rng(0)
    H = 3
    A = np.array([[0.8, 0.1], [-0.2, 0.7]])
    series = _var_series(rng, 4000, A)
    hist, fut = _histories(series, H)
    model = dynamics.TokenDynamics.fit(hist, fut)
    # mean prediction in the original space should track A @ x_t; only the
    # newest lag carries the state, so the older lags must get ~zero weight
    preds = np.stack([model.step(h, np.random.default_rng(0)) for h in hist[:500]])
    target = hist[:500, -1] @ A.T
    err = np.abs(preds - target).mean()
    scale = np.abs(target).mean()
    assert err < 0.25 * scale
    # the model's residual scale should be near the injected 0.5
    resid_sd = np.sqrt(np.diag(model.noise @ model.noise.T))
    assert np.all(resid_sd > 0.2) and np.all(resid_sd < 1.2)


def test_rollout_receives_exactly_h_frames_and_is_deterministic():
    rng = np.random.default_rng(1)
    series = _ou_series(rng, 500, 2)
    H = 3
    hist, fut = _histories(series, H)
    model = dynamics.TokenDynamics.fit(hist, fut)
    obs = series[100:103]
    a = dynamics.generate(model, obs, steps=5, samples=4, seed=7)
    b = dynamics.generate(model, obs, steps=5, samples=4, seed=7)
    assert a.shape == (4, 5, 2)
    np.testing.assert_array_equal(a, b)


def test_rollout_rejects_wrong_history_length():
    rng = np.random.default_rng(2)
    series = _ou_series(rng, 200, 2)
    hist, fut = _histories(series, 3)
    model = dynamics.TokenDynamics.fit(hist, fut)
    with pytest.raises(ValueError):
        dynamics.generate(model, series[:2], steps=3, samples=2, seed=0)
    with pytest.raises(ValueError):
        dynamics.generate(model, series[:3], steps=0, samples=2, seed=0)


def test_rollout_does_not_accept_future_frames():
    """The API surface is the guarantee: one H-frame array and nothing else."""
    import inspect
    params = list(inspect.signature(dynamics.generate).parameters)
    assert params == ["model", "observed", "steps", "samples", "seed"]


def test_token_standardisation_keeps_units_from_mixing():
    """A token 1000x larger must not dominate the fit of the other tokens."""
    rng = np.random.default_rng(3)
    a = _ou_series(rng, 2000, 1)
    b = 1000.0 * _ou_series(rng, 2000, 1)
    series = np.concatenate([a, b], axis=1)
    hist, fut = _histories(series, 2)
    model = dynamics.TokenDynamics.fit(hist, fut)
    preds = np.stack([model.step(h, np.random.default_rng(0)) for h in hist[:300]])
    # each token's error must be measured on its own scale
    rel_a = np.abs(preds[:, 0] - hist[:300, -1, 0]).mean() / np.abs(hist[:, -1, 0]).mean()
    rel_b = np.abs(preds[:, 1] - hist[:300, -1, 1]).mean() / np.abs(hist[:, -1, 1]).mean()
    assert rel_a < 0.5 and rel_b < 0.5


def test_readout_recovers_a_linear_target():
    rng = np.random.default_rng(4)
    series = _ou_series(rng, 3000, 2)
    hist, _ = _histories(series, 2)
    y = 2.0 * hist[:, -1, 0] - 1.5 * hist[:, -1, 1] + 0.3
    r = dynamics.Readout.fit(hist, y)
    mean, _ = r.predict(hist[:200])
    assert np.abs(mean.ravel() - y[:200]).mean() < 0.2 * np.abs(y[:200]).mean()


def test_closure_probe_reports_positive_gap_when_history_is_missing():
    rng = np.random.default_rng(5)
    H = 2
    slow = _ou_series(rng, 4000, 1, rate=0.95)
    # a fast hidden driver: the observable is the slow part, the driver is only
    # in the "full" history, and it predicts the next slow step
    hidden = _ou_series(rng, 4000, 1, rate=0.2)
    observed = slow + 0.5 * hidden
    hist_all, fut_all = dynamics.make_windows(
        np.concatenate([observed, hidden], axis=1), H)
    train = slice(0, 2000)
    held = slice(2002, None)
    out = dynamics.closure_probe(hist_all[train, :, :1], hist_all[train, :, 1:],
                                 fut_all[train, :, :1],
                                 evaluation=(hist_all[held, :, :1], hist_all[held, :, 1:],
                                             fut_all[held, :, :1]))
    assert np.isfinite(out["gap"])
    # the probe must report the sign, not clamp it
    assert out["gap"] == pytest.approx(out["nll_variables"] - out["nll_variables_plus_full"])
    assert out["gap"] > 0


def test_closure_probe_reports_zero_gap_when_variables_are_closed():
    """A closed variable pair must show no gain from a redundant history."""
    rng = np.random.default_rng(6)
    H = 2
    series = _var_series(rng, 4000, np.array([[0.85, 0.05], [0.0, 0.75]]))
    hist, fut = dynamics.make_windows(series, H)
    # extra is a deterministic function of the history already present
    extra = (hist[:, :, :1] * 2.0 + 1.0)
    out = dynamics.closure_probe(hist[:2000], extra[:2000], fut[:2000],
                                 evaluation=(hist[2002:], extra[2002:], fut[2002:]))
    assert abs(out["gap"]) < 0.05


def test_split_windows_never_overlaps_trajectories():
    tr, va, te = dynamics.split_windows(20, holdout_frac=0.25, seed=0)
    assert len(tr) == 10 and len(va) == 5 and len(te) == 5
    assert not set(tr) & set(va) and not set(tr) & set(te) and not set(va) & set(te)
    assert sorted(tr + va + te) == list(range(20))
