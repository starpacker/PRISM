import numpy as np
import pytest

from prism.v2.taskspec import parse_task


def path_task():
    return parse_task(dict(id="distance", observable={"op": "gyration"},
        prediction={"type": "path", "unit": "nm", "horizon_ns": 2},
        protocol={"observed_history_ns": 2, "stride_ns": 1}))


def test_benchmark_model_receives_only_observed_history():
    from prism.v2.benchmark import benchmark_case, evaluate_case

    task = path_task()
    case = benchmark_case(task, np.array([1., 2., 3., 4., 5.]), origin=2)
    changed = benchmark_case(task, np.array([1., 2., 3., 8., 9.]), origin=2)

    def persistence(prefix, steps):
        np.testing.assert_array_equal(prefix, [1., 2., 3.])
        assert not prefix.flags.writeable
        return np.full((1, steps), prefix[-1])

    assert evaluate_case(case, persistence) == pytest.approx(1.5)
    assert evaluate_case(changed, persistence) == pytest.approx(5.5)


def test_case_does_not_alias_source_buffer():
    from prism.v2.benchmark import benchmark_case

    source = np.arange(5.0)
    case = benchmark_case(path_task(), source, origin=2)
    source[:] = 0
    np.testing.assert_array_equal(case.label.values, [3., 4.])
    assert not case.label.values.flags.writeable


def test_benchmark_case_checks_history_and_separates_event_risk_set():
    from prism.v2.benchmark import benchmark_case

    task = parse_task(dict(id="event", observable={"op": "gyration"},
        prediction={"type": "first_passage", "unit": "nm", "horizon_ns": 2,
                    "dwell_ns": 2, "threshold": 2, "direction": "above"},
        protocol={"observed_history_ns": 2, "stride_ns": 1}))
    with pytest.raises(ValueError, match="history"):
        benchmark_case(task, np.array([1., 2., 3., 3., 4.]), origin=1)
    assert benchmark_case(task, np.array([1., 2., 3., 3., 4.]), origin=2) is None
    case = benchmark_case(task, np.array([1., 1., 2., 3., 4.]), origin=2)
    assert case.label.event and case.label.event_time_ns == 1


def test_benchmark_rejects_off_grid_protocol():
    from prism.v2.benchmark import benchmark_case

    task = parse_task(dict(id="bad", observable={"op": "gyration"},
        prediction={"type": "path", "unit": "nm", "horizon_ns": 2.4},
        protocol={"observed_history_ns": 2, "stride_ns": 1}))
    with pytest.raises(ValueError, match="grid"):
        benchmark_case(task, np.ones(8), origin=3)
