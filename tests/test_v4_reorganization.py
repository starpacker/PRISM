import numpy as np

from prism.v4 import reorganization as ro


def test_d_is_unbiased_under_unequal_noise():
    rng = np.random.default_rng(0)
    mu = rng.normal(size=50)
    ds = [ro.between_minus_within(mu + rng.normal(0, .1, (5, 50)), mu + rng.normal(0, .5, (5, 50)))["D"]
          for _ in range(2000)]
    se = np.std(ds) / np.sqrt(len(ds))
    assert abs(np.mean(ds)) < 3 * se


def test_d_detects_mean_shift():
    rng = np.random.default_rng(1)
    mu = rng.normal(size=50)
    out = ro.between_minus_within(mu + rng.normal(0, .1, (5, 50)), mu + .3 + rng.normal(0, .1, (5, 50)))
    assert abs(out["D"] - .09) < .02
    p, n = ro.permutation_p(mu + rng.normal(0, .1, (5, 50)), mu + .3 + rng.normal(0, .1, (5, 50)))
    assert n == 252 and p <= 2 / 252


def test_frame_observables_rigid_native():
    rng = np.random.default_rng(2)
    ca = np.cumsum(rng.normal(0, .2, (30, 3)), 0)
    edges, lengths = __import__("prism.v3.t15_native_contacts", fromlist=["x"]).native_edges(ca)
    keep, inc = ro.residue_incidence(edges, 30)
    R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    frames = np.stack([ca, ca @ R.T + 1.])
    q, r, co = ro.frame_observables(ro.formed(frames, edges, lengths), edges, inc)
    assert np.allclose(q, 1) and np.allclose(r, 0) and np.allclose(co, 1)
    assert ro.formed(frames, edges, lengths, tolerant=True).all()


def test_cell_rule_uses_coverage_only():
    counts = {413: np.array([[0, 12, 30, 50]] * 5), 450: np.array([[40, 20, 15, 2]] * 5)}
    assert ro.eligible_bins(counts, 10, 3) == [1, 2]
    assert ro.choose_cell(counts, 10, 3) == 2
