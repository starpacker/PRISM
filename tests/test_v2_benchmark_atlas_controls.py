import importlib.util

import numpy as np
import pytest


def test_controls_entrypoint_is_importable():
    assert importlib.util.find_spec("scripts.v2_benchmark_atlas_controls") is not None


def test_event_climatology_fits_only_eligible_training_windows_per_direction():
    from scripts.v2_benchmark_atlas_controls import train_climatology

    def case(track, formation, broken):
        return dict(track=track, queries=[
            dict(family="T04", kind=kind, risk_windows=[{"event_lead": label} for label in labels])
            for kind, labels in (("formation", formation), ("break", broken))
        ])

    output = train_climatology([
        case("train", [1, None, None], [None, 2]),
        case("train", [None], [None]),
        case("validation_replica", [1, 1, 1], [1, 1]),
        case("validation_protein", [1, 1], [2, 2]),
    ])
    assert output == {"formation": {"rate": 0.25, "events": 1, "eligible": 4},
                      "break": {"rate": 1 / 3, "events": 1, "eligible": 3}}


def test_controls_report_protein_macro_with_explicit_matched_denominator():
    from scripts.v2_benchmark_atlas_controls import summarize

    def row(name, origin, score):
        return dict(track="validation_replica", family="T02", kind="phi",
                    cluster=name, system=name, replica=2, query="task",
                    origin=origin, scores={"persistence": score, "target_history_var": score / 2})

    table = summarize([row("a", 20, 0), row("a", 91, 0), row("b", 20, 1)])
    result = table["validation_replica"]["T02"]["persistence"]
    assert result["macro_score"] == pytest.approx(0.5)
    assert result["per_protein"] == {"a": 0.0, "b": 1.0}
    assert result["eligible_windows"] == 3
    assert result["clusters"] == 2


def test_decoders_preserve_circular_orientation_and_positive_distance():
    from scripts.v2_benchmark_atlas_controls import decode, encode

    angles = np.array([-3.0, 0, 2.0])
    np.testing.assert_allclose(decode("T02", encode("T02", angles)), angles)
    distances = np.array([0.5, 0.8, 2.0])
    np.testing.assert_allclose(decode("T04", encode("T04", distances)), distances)
