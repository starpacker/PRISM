import numpy as np

from prism.v2.dynamics import TokenDynamics, generate_batch
from prism.v3.mixed_history_var import MixedHistoryVAR
from prism.v3.physical_var import generate_pool_angles, generate_scalar_mixed


def test_scalar_mixed_feedback_replays_existing_mixed_var_exactly():
    rng = np.random.default_rng(512)
    traces = (rng.normal(size=160), np.exp(rng.normal(size=160)), rng.normal(size=160))
    fit = MixedHistoryVAR.fit(("torsion", "distance", "torsion"), (3, 1, 1), traces)
    observed = (traces[0][90:93][None], traces[1][92:93][None], traces[2][92:93][None])
    noise = rng.normal(size=(1, 8, 50, 5))
    np.testing.assert_array_equal(generate_scalar_mixed(fit, observed, noise), fit.generate(observed, noise))


def test_pooled_var_reencodes_unit_circle_only_from_carried_scalar_angles():
    model = TokenDynamics(1, np.zeros(2), np.ones(2), np.array([[1.2, .8], [.6, 1.5], [.2, -.7]]), np.eye(2))
    start = np.array([[.2]])
    noise = np.zeros((1, 1, 4, 2))
    angles = generate_pool_angles(model, start, noise)[0, 0]
    knot = start.item()
    for theta in angles:
        vector = model.step_with_innovation(np.array([[[np.sin(knot), np.cos(knot)]]]), np.zeros((1, 2)))
        knot = np.arctan2(vector[0, 0], vector[0, 1])
        assert abs(theta-knot) < 1e-15
    ambient = generate_batch(model, np.stack((np.sin(start), np.cos(start)), axis=-1), noise)[0, 0]
    assert abs(angles[-1] - np.arctan2(*ambient[-1])) > 1e-3
