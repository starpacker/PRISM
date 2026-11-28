import json

import numpy as np
import pytest

from prism.v2 import benchmark, benchmark_scores, taskspec


def specification():
    return {
        "id": "chi1_leaving_core",
        "observable": dict(op="torsion", **{k: f"A:1:{a}" for k, a in zip("abcd", ("N","CA","CB","CG"))}),
        "prediction": {
            "type": "circular_first_passage", "unit": "rad", "horizon_ns": .5, "dwell_ns": .2,
            "circular_cores": {"centers_rad": np.deg2rad([-60, 60, 180]).tolist(),
                               "half_width_rad": np.pi/4, "initial_dwell_frames": 2}},
        "protocol": {"observed_history_ns": .2, "stride_ns": .1},
    }


def test_score_uses_registered_circular_onset_and_prefix_only():
    task = taskspec.parse_task(specification())
    assert taskspec.parse_task(json.dumps(task.raw)).hash == task.hash
    angles = np.deg2rad([0, 179,-179, 60,0,135,-105,-15])
    case = benchmark.benchmark_case(task, angles, 2)
    assert case.label.event_frame == 6
    assert case.label.event_time_ns == pytest.approx(.4)
    generated = np.deg2rad([[0,60,60,0,0], [60,180,0,180,60]])
    cdf = benchmark_scores.circular_passage_cdf(task, case.prefix, generated)
    np.testing.assert_array_equal(cdf, [0,.5,.5,.5])
    expected = (0 + .25 + .25 + .25) / 4
    assert benchmark.evaluate_case(case, lambda prefix, length: generated) == expected
    assert benchmark_scores.score_passage_cdf(task, cdf, case.label) == expected
    assert benchmark_scores.score_paths(task, generated, case.label, prefix=case.prefix, survival=False) == .25
    # The last frame alone cannot establish an onset. Changing the reference leaves the readout unchanged.
    changed = benchmark.benchmark_case(task, np.deg2rad([0,179,-179,179,-179,0,180,60]), 2)
    assert changed.label.censored
    np.testing.assert_array_equal(benchmark_scores.circular_passage_cdf(task, changed.prefix, generated), cdf)
    assert benchmark.evaluate_case(changed, lambda prefix, length: generated) == 3/16


def test_initial_risk_requires_stable_non_gap_core_and_exact_prefix():
    task = taskspec.parse_task(specification())
    for last in ([60,180], [0,0], [60,0]):
        assert benchmark.benchmark_case(task, np.deg2rad([0,*last,60,60,60,60,60]), 2) is None
    with pytest.raises(ValueError, match="prefix"):
        benchmark_scores.circular_passage_cdf(task, np.zeros(4), np.zeros((1,5)))
    with pytest.raises(ValueError, match="eligible"):
        benchmark_scores.circular_passage_cdf(task, np.zeros(3), np.zeros((1,5)))


@pytest.mark.parametrize("change", ["overlap","wrap_duplicate","nan","zero_width","fractional","short_prefix","threshold","short_horizon","off_grid"])
def test_invalid_circular_semantics_rejected_statically(change):
    d = specification()
    p, c = d["prediction"], d["prediction"]["circular_cores"]
    if change == "overlap": c["half_width_rad"] = np.pi/3
    if change == "wrap_duplicate": c["centers_rad"] = [-np.pi, np.pi]
    if change == "nan": c["centers_rad"][0] = float("nan")
    if change == "zero_width": c["half_width_rad"] = 0.
    if change == "fractional": c["initial_dwell_frames"] = 1.9
    if change == "short_prefix": c["initial_dwell_frames"] = 4
    if change == "threshold": p.update(threshold=1., direction="below")
    if change == "short_horizon": p["dwell_ns"] = .6
    if change == "off_grid": p["dwell_ns"] = .22
    with pytest.raises(ValueError):
        taskspec.parse_task(d)


def test_arbitrary_core_count_and_dwell():
    d = specification()
    p = d["prediction"]
    p["circular_cores"] = {"centers_rad": [0,np.pi], "half_width_rad": .1, "initial_dwell_frames": 1}
    p["dwell_ns"] = .3
    task = taskspec.parse_task(d)
    case = benchmark.benchmark_case(task, [1,1,0, 2,2,np.pi,-np.pi,np.pi], 2)
    assert case.label.event_frame == 5
    paths = np.array([[0,0,np.pi,-np.pi,np.pi]])
    np.testing.assert_array_equal(benchmark_scores.circular_passage_cdf(task, case.prefix, paths), [0,0,1])


def test_cartesian_readout_compiles_the_registered_quartet_on_generated_frames():
    from prism.v2.operators import Structure

    task = taskspec.parse_task(specification())
    angles = np.deg2rad([[0,60,60,0,0], [60,180,0,180,60]])
    prefix = np.deg2rad([0, 179, -179])
    xyz = np.zeros((2,5,4,3))
    xyz[:,:,0,1] = 1.
    xyz[:,:,2:,0] = 1.
    xyz[:,:,3,1] = np.cos(angles)
    xyz[:,:,3,2] = np.sin(angles)
    ref = Structure(xyz[:1,0] + 10, np.ones(4), np.ones(4, dtype=int), np.array(["LEU"]*4),
                    np.array(["N","CA","CB","CG"]), np.array(["A"]*4), np.array(["N","C","C","C"]))
    np.testing.assert_array_equal(benchmark_scores.circular_cdf_from_coordinates(task, prefix, ref, xyz), [0,.5,.5,.5])
    with pytest.raises(ValueError, match="coordinates"):
        benchmark_scores.circular_cdf_from_coordinates(task, prefix, ref, xyz[:,:-1])
