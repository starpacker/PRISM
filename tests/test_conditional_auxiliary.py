import numpy as np
import pytest

from prism.v3.conditional_auxiliary import conditional_risks, hold_layout, same_torsion


def test_fixed_target_probe_detects_a_hidden_predictive_variable():
    rng = np.random.default_rng(7)
    target = rng.normal(0, .14, 400)
    hidden = rng.choice([-1., 1.], 400)
    noise = rng.choice([-1., 1.], 400)
    fit, held = np.arange(12, 150), np.arange(240, 370)
    outcome = (hidden > 0).astype(float)
    baseline, longer, auxiliary = conditional_risks(
        "torsion", target, np.stack([hidden, noise]), ("torsion", "torsion"),
        fit, held, outcome[fit, None], outcome[held, None], horizon=50,
    )
    assert auxiliary[0] < .025
    assert min(baseline, longer, auxiliary[1]) > .20


def test_retention_matches_four_physical_samples_for_history_and_auxiliary_arms():
    target = np.arange(21.)
    aux = np.arange(10., 31.)
    base = hold_layout(target)
    extra = hold_layout(target, extended=True)
    added = hold_layout(target, aux)
    np.testing.assert_array_equal(added[0], base[0])
    np.testing.assert_array_equal(added[1], [30.])
    np.testing.assert_array_equal(extra[0], [17., 18., 19., 20.])
    assert sum(v.nbytes for v in extra) == sum(v.nbytes for v in added) == 32
    with pytest.raises(ValueError, match="exclusive"):
        hold_layout(target, aux, extended=True)


def test_equivalent_rotamer_with_reversed_atom_order_is_not_an_auxiliary():
    support = ((4,), (5,), (6,), (7,))
    assert same_torsion("torsion", support[::-1], support)
    assert not same_torsion("torsion", ((4,), (5,), (6,), (21,)), support)
    assert not same_torsion("angle", support, support)
