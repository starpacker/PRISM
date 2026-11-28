import numpy as np
import pytest

from prism.v2.relational_dynamics import KINDS, FEATURE_COUNT, RelationalDynamics, generate_paths


def model():
    drift = np.zeros(FEATURE_COUNT)
    typed = np.zeros((len(KINDS), FEATURE_COUNT))
    drift[2] = .13  # last increment
    drift[7:] = .09  # shared incoming messages
    log_variance = np.zeros_like(drift)
    log_variance[0] = -4.
    return RelationalDynamics(drift, typed, log_variance, typed.copy())


def test_set_equivariance_ragged_histories_and_cross_variable_influence():
    kinds = ['torsion', 'distance', 'soft_contact', 'angle', 'gyration']
    obs = [[3.1, -3.12], [.19], [.2, .8, .6], [.65], [.85, 1.1]]
    refs = [-3.12, .24, 0., np.pi, 1.]
    z = np.random.default_rng(74).normal(size=(1, 5, 6, 5))
    def run(order):
        return generate_paths(model(), [kinds[i] for i in order], [obs[i] for i in order],
                              [refs[i] for i in order], innovations=z[...,order])
    a = run([0, 1, 2, 3, 4])
    permutation = [2, 0, 4, 3, 1]
    np.testing.assert_allclose(a[...,permutation], run(permutation), atol=2e-13)
    assert (np.abs(a[...,0]) <= np.pi).all()
    assert (a[...,[1,4]] > 0).all()
    assert ((a[...,2] >= 0) & (a[...,2] <= 1)).all()
    assert ((a[...,3] >= 0) & (a[...,3] <= np.pi)).all()
    obs[1] = [.55]
    assert not np.allclose(a[...,0], run([0, 1, 2, 3, 4])[...,0])


def test_singleton_clock_phase_history_and_noise_contract():
    m = model()
    assert m.stride_ns == .1
    def sample(values):
        return generate_paths(m, ['torsion'], [values], [-.5], seed=42, draws=3, steps=7)
    np.testing.assert_allclose(sample([3.0, -3.1]), sample([3.0+2*np.pi, -3.1]), atol=2e-13)
    assert not np.allclose(sample([-3.1]), sample([3.0, -3.1]))
    with pytest.raises(ValueError):
        generate_paths(m, ['distance'], [[0.]], [1.], seed=0, draws=2, steps=2)
    with pytest.raises(ValueError):
        generate_paths(m, ['distance'], [[1.]], [1.], innovations=np.zeros((1,2,2,2)))


def test_training_registration_only_admits_original_canonical_R1():
    from scripts.v2_train_relational_dynamics import training_registration
    cases = training_registration()
    assert len(cases) == len({c["cluster"] for c in cases}) == 30
    assert all(c["track"] == "train" and c["replica"] == 1 and len(c["sidechains"]) == 2 for c in cases)


def test_separately_sampled_set_losses_produce_real_shared_and_relational_effects():
    from scripts.v2_train_relational_dynamics import fit_parameters
    rng = np.random.default_rng(14)
    n = 600
    x = rng.normal(size=(n, FEATURE_COUNT))
    x[:,0] = 1
    kinds = np.arange(n) % len(KINDS)
    y = .38*x[:,8] + .05*x[:,2] + rng.normal(size=n)*.02
    model, run = fit_parameters(x, kinds, y, np.ones(n))
    assert model.drift[8] > .2
    assert run["n_rows"] == n and np.isfinite(run["final_gaussian_nll"])


def test_fold_access_rejects_held_trajectory_even_when_present_in_archive():
    from scripts.v2_train_relational_dynamics_folds import TrainingOnly, partition
    cases = [{"cluster": f"c{i}", "system": f"s{i}"} for i in range(30)]
    folds = {c["cluster"]: i%5 for i,c in enumerate(cases)}
    allowed, held = partition(cases,folds,2)
    view = TrainingOnly({"s0":17,"s2":float("nan")},allowed)
    assert len(allowed) == 24 and len(held) == 6 and view["s0"] == 17
    with pytest.raises(ValueError,match="withheld"):
        _ = view["s2"]
