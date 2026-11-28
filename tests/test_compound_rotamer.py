import numpy as np

from prism.v2.taskspec import parse_task


def test_joint_rotamer_hit_depends_on_paired_paths_not_marginal_probabilities():
    from prism.v2.compound_rotamer import JointRotamerTask

    spec = dict(observable=dict(op="torsion", a="A:2:N", b="A:2:CA", c="A:2:CB", d="A:2:OG"),
        prediction=dict(type="circular_first_passage", horizon_ns=.5, unit="rad", dwell_ns=.2,
            circular_cores=dict(centers_rad=[-1.,1.], half_width_rad=.4, initial_dwell_frames=2)),
        protocol=dict(observed_history_ns=.2, stride_ns=.1))
    second = dict(spec, observable=dict(op="torsion",a="A:3:N",b="A:3:CA",c="A:3:CB",d="A:3:OG"))
    task = JointRotamerTask((parse_task(spec),parse_task(second)))
    observed = np.full((2,3), -1.)
    first = np.array([[1.,1.,1.,1.,1.],[-1.,-1.,-1.,-1.,-1.]])
    second = first[::-1]
    assert np.array_equal(task.forecast_cdf(observed, np.stack((first, second))), np.zeros(4))
    assert np.array_equal(task.forecast_cdf(observed, np.stack((first, first))), np.full(4,.5))
    assert task.observed_onset(observed, np.stack((first[0], [-1.,1.,1.,1.,1.]))) == 2
    assert task.observed_onset(observed, np.stack((first[0], second[0]))) is None
