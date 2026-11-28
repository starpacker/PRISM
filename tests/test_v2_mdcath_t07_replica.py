import json

import numpy as np
import pytest


def test_replica_cohort_uses_same_training_groups_and_excludes_used_trajectories():
    from scripts.v2_benchmark_mdcath_t07_replica import replica_domains

    training = dict(track="train", system="alpha", cluster="g1", replicas=[0, 1], file="alpha.h5")
    development = dict(track="validation_protein", system="beta", cluster="g2", replicas=[3], file="beta.h5")
    protocol = dict(domains=[training, development], temperatures=[320],
                    groups={"train": ["g1"], "validation_protein": ["g2"]})
    registered = dict(rows=[dict(system="alpha", temperature_k=320, replica=r) for r in (0, 1)])
    cohort = replica_domains(protocol, registered)

    assert cohort == [dict(training, track="validation_replica", replicas=[2])]
    assert training["replicas"] == [0, 1]
    used = dict(rows=[*registered["rows"], dict(system="alpha", temperature_k=320, replica=2)])
    with pytest.raises(ValueError, match="already used"):
        replica_domains(protocol, used)


def test_holdout_forecast_precedes_label_extraction_and_uses_only_permitted_history(monkeypatch):
    from scripts import v2_benchmark_mdcath_t07_replica as trial

    values = np.array([0., 0.25, 0., 0.25, 0.25, 0.25, 0., 0.])
    visited = []
    labels = trial.coverage.event_labels

    def forecast(origins, history):
        visited.append("forecast")
        np.testing.assert_array_equal(origins, [2])
        np.testing.assert_array_equal(history, [[0., .25, 0.]])
        return {"arm": np.array([[.3]])}

    def label_after_generation(*args, **kwargs):
        assert visited == ["forecast"]
        visited.append("label")
        return labels(*args, **kwargs)

    monkeypatch.setattr(trial.coverage, "event_labels", label_after_generation)
    labelled, origins, history, onsets, probabilities = trial.forecast_before_labels(
        values, [2, 3, 6], 3, 4, forecast)

    assert visited == ["forecast", "label"]
    assert labelled["initial_event_state"] == labelled["incomplete_future"] == 1
    assert onsets == [3]
    assert history.shape == (len(origins), 3)
    np.testing.assert_array_equal(probabilities["arm"], [[.3]])
    assert json.loads(json.dumps(labelled))["positive_onset_frames"] == [[2, 3]]
