import numpy as np
import pytest

from prism.v3.joint_representation import dependence_basis, fit_dependence, predict_dependence


def test_joint_basis_contains_independent_and_both_extreme_couplings():
    margins = np.array([[[.1, .5, .9], [.3, .4, .8]]])
    base, basis = dependence_basis(margins)
    np.testing.assert_allclose(base, [[.03, .2, .72]])
    np.testing.assert_allclose(base + basis[..., 0], [[.1, .4, .8]])
    np.testing.assert_allclose(base + basis[..., 1], [[0., 0., .7]], atol=1e-15)
    assert np.all(np.diff(base + basis[..., 0], axis=-1) >= 0)
    assert np.all(np.diff(base + basis[..., 1], axis=-1) >= 0)


def test_invalid_marginal_cdf_cannot_be_used_as_a_dependence_feature():
    with pytest.raises(ValueError, match="CDF"):
        dependence_basis(np.array([[[.2, .1], [.4, .6]]]))


def test_observed_context_can_recover_dependence_with_identical_margins():
    context = np.repeat([[-1.], [1.]], 200, axis=0)
    margins = np.full((400, 2, 3), .5)
    # Both arms have the same supplied marginal probabilities. In one group
    # the events always disagree and in the other they occur together.
    outcome = np.repeat(np.tile([[0.], [1.]], (200, 1)), 3, axis=1)
    outcome[:200] = 0.
    model = fit_dependence(context, margins, outcome, penalty=.0001)
    fitted = predict_dependence(model, context, margins)
    assert np.all((0 <= fitted) & (fitted <= .5))
    assert np.all(fitted[:200] < .05)
    assert np.all(fitted[200:] > .45)
