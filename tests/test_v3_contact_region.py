import numpy as np
import pytest

from prism.v3 import region_critic
from prism.v3.contact_region import ContactProbe, rank_transfer


def test_contact_probe_replays_the_training_only_linear_critic():
    rng = np.random.default_rng(41)
    series = np.vstack((.8 + .1*rng.normal(size=230), rng.uniform(-np.pi, np.pi, 230)))
    kinds = ("distance", "torsion")
    lengths = (4, 1)
    fit, held = np.arange(20, 75), np.arange(130, 200)
    event = (series[0] + .17*np.sin(series[1]) > .8).astype(float)
    history = lambda ids: tuple(trace[ids[:, None] - np.arange(h-1, -1, -1)]
                                for trace, h in zip(series, lengths, strict=True))
    expected = region_critic.risks(series, kinds, (((0, 4), (1, 1)),), fit, held, event[fit, None],
                                   event[held, None], "T04", order=1, ridge=.3, draws=8)[0]
    model = ContactProbe.fit(kinds, history(fit), event[fit], ridge=.3)
    prediction = model.predict(kinds, history(held))
    np.testing.assert_allclose((prediction-event[held])**2, expected, atol=1e-13)
    assert not np.allclose(prediction, model.predict(kinds, (history(held)[0], history(held)[1][::-1])))
    with pytest.raises(ValueError, match="histories"):
        model.predict(kinds, (history(held)[0][:, -3:], history(held)[1]))


def test_rank_transfer_keeps_unresolved_distinct_from_reverse():
    got = rank_transfer([-.1, .1, -.1, -.001, .10], [.07, -.1, -.02, .5, .001], .01)
    assert got == dict(pairs=5, material=4, reverse=2, concordant=1, unresolved=1, reverse_fraction=.5)
