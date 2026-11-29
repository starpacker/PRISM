import numpy as np
from scipy.special import ndtr

from prism.v3 import angular_censor, angular_phase, t03_dwell_feedback as feedback


class ConstantPredictor:
    def __init__(self, mass):
        self.mass = np.asarray(mass)

    def predict_proba(self, inputs):
        return np.broadcast_to(self.mass, (len(inputs), len(self.mass)))


def constant_kernel():
    angles = np.linspace(-np.pi, np.pi, 256, endpoint=False)
    family = np.zeros(len(angles), dtype=int)
    return dict(age_cap=21, legacy_cap=21, decay=.9, signed=True,
                hazard=ConstantPredictor([.8, .2]), destination=ConstantPredictor([.2, .2, .3, .3]),
                emission=angular_phase.train_emissions(family, angles, angles))


def test_zero_feedback_replays_exact_base_and_auxiliary_stays_physical():
    model = constant_kernel()
    history = np.array([[-1., -1.4, -1.2], [2., 1.9, 2.1]])
    static = np.zeros((2, 2))
    family = np.zeros(2, dtype=int)
    noise = np.random.default_rng(6).normal(size=(2, 3, 12, 4))
    draws = ndtr(noise[..., :3])
    expected = angular_censor.sample_paths(model, history, static, family, draws)
    for kind, extra in ((None, None), ("distance", np.array([.4, .7]))):
        state = feedback.initialize(history, model, extra)
        params = None if kind is None else dict(peer_coef=np.zeros(10), peer_sigma=.1)
        actual = feedback.generate(model, params, kind, state, static, family, draws, noise[..., 3],
                                   anchors=extra, strength=0.)
        assert state.shape == (2, 4)
        np.testing.assert_array_equal(expected, actual[..., 0])
        if kind:
            assert (actual[..., 1] > 0).all()


def test_signed_dwell_age_remains_in_four_scalars():
    model = constant_kernel()
    history = np.full((1, 21), -1.)
    state = feedback.initialize(history, model, None)
    assert state.nbytes == 32
    assert state[0, 1] == -21.
    moved = feedback.advance(state, [2.1], None, model)
    assert moved[0, 1] == 1.
    assert moved[0, 3] > 0.
