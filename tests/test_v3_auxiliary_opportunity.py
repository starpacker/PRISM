import numpy as np
import pytest

from prism.v3.auxiliary_opportunity import blocks, probe_risks, shortlist
from scripts.v2_benchmark_task_coverage import circular_energy
from scripts.v2_replay_t03_taskspec import dsl
from scripts.v3_audit_auxiliary_opportunity import diagnostic_budget
from prism.v2.taskspec import parse_task


def test_three_time_blocks_exclude_entire_observation_and_future():
    config = dict(fit=[20, 36, 2], select=[60, 76, 2], held=[100, 116, 2])
    result = blocks(config, history=21, horizon=5, frames=122)
    assert result["fit"][0] == 20 and result["held"][-1] == 114
    with pytest.raises(ValueError, match="overlap"):
        blocks(config, history=21, horizon=6, frames=122)


def test_operator_balanced_shortlist_masks_and_tie_breaks():
    assert shortlist(np.array([.1, .1, .05, .2, .3]), ("a", "a", "a", "b", "b"), 2) == (0, 2, 3, 4)


def test_t03_budget_override_is_experimental_and_keeps_the_native_task_identity():
    observable = {"op": "torsion", **{key: {"op": "center", "select": {"residues": [5], "names": [name]}}
                                     for key, name in zip("abcd", ("N", "CA", "CB", "CG"), strict=True)}}
    task = parse_task(dsl({"id": "side_chain", "observable": observable}))
    saved = task.hash
    assert task.budget.max_dim == 1
    protocol = {"t03_layout_max_dim": 3}
    actual = diagnostic_budget(protocol, "T03", task)
    assert actual.max_dim == 3 and actual.max_history_ns == task.budget.max_history_ns
    assert actual.max_program_nodes == task.budget.max_program_nodes
    assert diagnostic_budget(protocol, "T04", task) == task.budget
    assert task.hash == saved and task.budget.max_dim == 1


def test_pair_product_detects_joint_held_signal_under_equal_storage():
    rng = np.random.default_rng(72)
    state = rng.choice([-1., 1.], (3, 1000))
    fit, held = np.arange(25, 437), np.arange(520, 900)
    kind = ("distance",) * 3
    layouts = (((0, 5),), ((0, 4), (1, 1)), ((0, 4), (2, 1)), ((0, 3), (1, 1), (2, 1)))
    truth = (state[1] == state[2]).astype(float)[:, None]
    risk = probe_risks(state, kind, layouts, fit, held, truth[fit], truth[held], "T04", draws=8)
    assert min(risk[:3].mean(1)) > .2
    assert risk[3].mean() < .01
    randomized = rng.permutation(state[2])
    no_signal = np.stack((state[0], state[1], randomized))
    shuffled = probe_risks(no_signal, kind, layouts[-1:], fit, held, truth[fit], truth[held], "T04", draws=8)
    assert shuffled.mean() > .2


def test_circular_score_is_periodic_and_agrees_with_native_definition():
    rng = np.random.default_rng(12)
    series = rng.uniform(-np.pi, np.pi, (1, 140))
    fit, held = np.arange(5, 50), np.arange(75, 109)
    truth = series[0, np.arange(139) + 1][:, None]
    assert circular_energy(np.array([[-np.pi]]), np.array([np.pi])) < 1e-12
    kwargs = dict(kinds=("torsion",), layouts=(((0, 4),),), fit=fit, score=held,
                  yfit=truth[fit], truth=truth[held], family="T02", draws=8)
    a = probe_risks(series, **kwargs)
    b = probe_risks(series + 2 * np.pi, **kwargs)
    np.testing.assert_allclose(a, b, rtol=0., atol=1e-12)
