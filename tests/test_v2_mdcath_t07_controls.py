import numpy as np
import pytest

from scripts import v2_benchmark_mdcath_t07 as coverage


def test_regional_state_round_trips_and_scores_only_sustained_future_crossings():
    from scripts.v2_benchmark_mdcath_t07_controls import encode_loss, event_probabilities

    # An event at exactly the threshold needs three consecutive future frames.
    loss = np.array([[0.25, 0.25, 0.25, 0.0], [0.25, 0.0, 0.5, 1.0]])
    paths = encode_loss(loss, 4)[None, ..., None]
    np.testing.assert_array_equal(event_probabilities(paths, 4), [0.5])
    assert coverage.event_labels(np.r_[0.0, loss[0]], [0], 4)["positive_onset_frames"] == [[0, 1]]
    with pytest.raises(ValueError, match="residue counts"):
        encode_loss(np.array([0.26]), 4)


def test_case_pairing_preserves_risk_set_and_gives_only_allowed_prefixes():
    from scripts.v2_benchmark_mdcath_t07_controls import pair_windows

    values = np.array([0., 0.25, 0., 0.25, 0.25, 0.25, 0., 0.])
    starts = [2, 3]
    expected = coverage.event_labels(values, starts, horizon=4)
    origins, histories, onsets = pair_windows(values, starts, expected, width=3, horizon=4)
    np.testing.assert_array_equal(origins, [2])
    np.testing.assert_array_equal(histories, [[0., 0.25, 0.]])
    assert onsets == [3]
    with pytest.raises(ValueError, match="risk set"):
        pair_windows(values, starts, {**expected, "eligible_origins": [3]}, width=3, horizon=4)
    with pytest.raises(ValueError, match="history"):
        pair_windows(values, [0], coverage.event_labels(values, [0], 4), width=3, horizon=4)


def test_compact_memory_fits_the_same_origins_and_only_training_futures(monkeypatch):
    from collections import defaultdict
    from scripts import v2_benchmark_mdcath_t07_controls as trial

    values = np.zeros(35)
    values[10:13] = 0.5
    starts = np.array([2, 6, 14, 18])
    labels = coverage.event_labels(values, starts, horizon=16)
    paired = trial.pair_windows(values, starts, labels, width=3, horizon=16)
    example = ({"track": "train", "temperature_k": 320},
               {"code": "H", "residues": [0, 1, 2, 3]}, values, starts, paired)
    captured = {}

    def refine(model, observed, future, **kwargs):
        captured.update(observed=observed, future=future, options=kwargs)
        return model, {}

    monkeypatch.setattr(trial, "refine_streaming", refine)
    models, _, _, counts, _ = trial.fit_models([example], 3, defaultdict(float),
        compact_memory=True, horizon=16, stride_ns=1.)
    z = trial.encode_loss(values, 4)
    np.testing.assert_array_equal(captured["observed"][:, :, 0], z[starts[:, None] + np.arange(-2, 1)])
    np.testing.assert_array_equal(captured["future"][:, :, 0], z[starts[:, None] + np.arange(1, 17)])
    assert captured["options"]["leads"] == (1, 2, 4, 8, 12, 16)
    assert counts["var:320:H"] == len(starts)
    assert models[320, "H", "stream2_refined"].cached_scalars == 2
    assert models[320, "H", 3].history == 3
    with pytest.raises(ValueError, match="training"):
        trial.fit_models([({"track": "validation_protein"}, *example[1:])], 3, defaultdict(float),
                         compact_memory=True, horizon=16, stride_ns=1.)
