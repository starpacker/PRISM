import numpy as np

from prism.v2.relational_dynamics import FEATURE_COUNT, KINDS, RelationalDynamics


def test_generated_direct_probe_depends_only_on_retained_state_and_fixed_noise():
    from prism.v2.proposed_t03_rollout import forecast_angles

    zero = np.zeros(FEATURE_COUNT)
    typed = np.zeros((len(KINDS), FEATURE_COUNT))
    model = RelationalDynamics(zero, typed, zero, typed)
    noise = np.zeros((1, 3, 5, 1))
    paths = forecast_angles(model, "torsion", [1., .5, .25], 0., 0., noise, direct=True)
    assert paths.shape == (3, 5)
    assert np.allclose(paths, .25)


def test_static_stochastic_readout_uses_one_offset_per_draw():
    from prism.v2.proposed_t03_rollout import bridge_angles, bridge_features

    values = np.ones((2, 4))
    width = bridge_features("distance", values, 1., 0.).shape[-1]
    state = dict(coef=np.zeros((width,2)).tolist(), residual=[.2, -.3])
    out = bridge_angles("distance", values, 1., 0., state, np.array([0,1]))
    assert np.allclose(out, [[.2]*4,[-.3]*4])
