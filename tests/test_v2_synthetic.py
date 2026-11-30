"""Tests for the controlled P1 synthetic systems (design v2.0 §10)."""
import numpy as np
import pytest

from prism.v2 import synthetic


def test_feature_recipes_are_deterministic_functions_of_x():
    X = np.array([[1.0, 2.0], [3.0, -1.0], [0.5, 0.5]])
    np.testing.assert_allclose(synthetic._feature("x1", X), X[:, 1])
    np.testing.assert_allclose(synthetic._feature("sum0,1", X), X[:, 0] + X[:, 1])
    np.testing.assert_allclose(synthetic._feature("diff0,1", X), X[:, 0] - X[:, 1])
    np.testing.assert_allclose(synthetic._feature("prod0,1", X), X[:, 0] * X[:, 1])
    np.testing.assert_allclose(synthetic._feature("tanhprod0,1", X),
                               np.tanh(2 * X[:, 0] * X[:, 1]))
    np.testing.assert_allclose(synthetic._feature("mean", X), X.mean(1))
    with pytest.raises(ValueError):
        synthetic._feature("magic", X)


def test_dataset_is_reproducible_for_a_fixed_seed():
    system = synthetic.SYSTEMS["ou_modes"]
    a = synthetic.dataset(system, task="slow", n_traj=4, n_steps=60, seed=7)
    b = synthetic.dataset(system, task="slow", n_traj=4, n_steps=60, seed=7)
    np.testing.assert_array_equal(a["features"], b["features"])
    np.testing.assert_array_equal(a["target"], b["target"])
    assert a["features"].shape == (4, 60, len(system.candidates))


def test_different_tasks_share_observables_but_not_targets():
    system = synthetic.SYSTEMS["ou_modes"]
    a = synthetic.dataset(system, task="slow", n_traj=3, n_steps=50, seed=11)
    b = synthetic.dataset(system, task="combo", n_traj=3, n_steps=50, seed=11)
    np.testing.assert_array_equal(a["features"], b["features"])
    assert not np.allclose(a["target"], b["target"])


def test_dataset_all_is_paired_across_tasks():
    system = synthetic.SYSTEMS["ou_modes"]
    data = synthetic.dataset_all(system, n_traj=3, n_steps=40, seed=5)
    assert set(data["targets"]) == set(system.tasks)
    one = synthetic.dataset(system, task="slow", n_traj=3, n_steps=40, seed=5)
    np.testing.assert_array_equal(data["targets"]["slow"], one["target"])


def test_candidates_never_reference_hidden_or_target_state():
    # every recipe is a pure function of a column combination of X
    for system in synthetic.SYSTEMS.values():
        cols = [int(c[1:]) for name, c in system.candidates
                if c.startswith("x") and c[1:].isdigit()]
        assert all(0 <= c < system.m for c in cols)
        # budget systems must be genuinely constrained
        if system.name in {"budget_three"}:
            assert system.max_dim < system.m


def test_unknown_task_is_rejected():
    with pytest.raises(KeyError):
        synthetic.dataset(synthetic.SYSTEMS["ou_modes"], task="nope",
                          n_traj=1, n_steps=20)