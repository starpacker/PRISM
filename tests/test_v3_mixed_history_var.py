import numpy as np
import pytest

from prism.v3.mixed_history_var import MixedHistoryVAR


def test_replays_different_history_lengths_without_future_inputs():
    rng = np.random.default_rng(56)
    coordinates = np.cumsum(rng.normal(0., .1, (2, 180)), axis=1)
    kinds = ("torsion", "distance")
    series = (coordinates[0], np.exp(coordinates[1]))
    model = MixedHistoryVAR.fit(kinds, (3, 1), series)
    histories = (series[0][100:103][None], series[1][102:103][None])
    innovations = rng.normal(size=(1, 16, 12, 3))
    paths = model.generate(histories, innovations)
    assert paths.shape == (1, 16, 12, 2)
    assert (abs(paths[..., 0]) <= np.pi).all() and (paths[..., 1] > 0.).all()
    np.testing.assert_array_equal(model.generate(histories, innovations), paths)
    with pytest.raises(ValueError, match="history"):
        model.generate((series[0][99:103][None], histories[1]), innovations)


def test_auxiliary_helps_a_cross_coupled_system_with_the_same_storage():
    rng = np.random.default_rng(75)
    driver = rng.normal(0., .3, 600)
    target = np.r_[0, driver[:-1]]
    traces = (np.exp(target), np.exp(driver))
    with_driver = MixedHistoryVAR.fit(("distance", "distance"), (1, 1), traces)
    target_only = MixedHistoryVAR.fit(("distance",), (2,), traces[:1])
    origin = 520
    initial = (traces[0][None, origin:origin+1], traces[1][None, origin:origin+1])
    joint = with_driver.generate(initial, np.zeros((1, 1, 1, 2)))[0, 0, 0, 0]
    base = target_only.generate((traces[0][None, origin-1:origin+1],), np.zeros((1, 1, 1, 1)))[0, 0, 0, 0]
    truth = traces[0][origin+1]
    assert abs(joint - truth) < 1e-3
    assert abs(base - truth) > 1e-2
