import numpy as np
import pytest

from prism.v2.deployment import readout_paths
from prism.v2.labels import label_future
from prism.v2.taskspec import parse_task


def site(residue, *, dwell=.2, horizon=.5):
    return dict(
        id=f"site-{residue}",
        observable=dict(op="torsion", a=f"A:{residue}:N", b=f"A:{residue}:CA",
                        c=f"A:{residue}:CB", d=f"A:{residue}:OG"),
        prediction=dict(type="circular_first_passage", horizon_ns=horizon, unit="rad", dwell_ns=dwell,
                        circular_cores=dict(centers_rad=[-1., 1.], half_width_rad=.4,
                                            initial_dwell_frames=2)),
    )


def conjunction(*children):
    return dict(id="paired", prediction=dict(type="and", children=children),
                protocol=dict(observed_history_ns=.2, stride_ns=.1), condition=dict(temperature_K=300))


def test_and_retains_ast_structure_and_inherits_physical_protocol():
    task = parse_task(conjunction(site(2), conjunction(site(3), site(4))))
    assert task.prediction.type == "and"
    assert task.prediction.children[1].prediction.type == "and"
    assert [leaf.id for leaf in task.leaves] == ["site-2", "site-3", "site-4"]
    assert task.horizon_frames == 5 and task.lead_count == 4
    assert all(leaf.protocol == task.protocol and leaf.condition == task.condition for leaf in task.leaves)
    assert len(task.hash) == 64
    assert task.hash != parse_task(conjunction(site(2), site(3), site(4))).hash


@pytest.mark.parametrize("bad", [
    site(3, horizon=.6),
    dict(site(3), protocol=dict(stride_ns=.2)),
    dict(site(3), prediction=dict(type="path", horizon_ns=.5, unit="rad")),
])
def test_and_rejects_mixed_clocks_or_non_passage_leaves(bad):
    with pytest.raises(ValueError, match="conjunction"):
        parse_task(conjunction(site(2), bad))


def test_joint_first_passage_uses_later_child_onset_and_explicit_censoring():
    task = parse_task(conjunction(site(2), site(3)))
    values = np.array([[-1., -1., -1., 1., 1., 1., 1., 1.],
                       [-1., -1., -1., -1., 1., 1., 1., 1.]])
    label = label_future(task, values, start=2)
    assert label.event is True and label.event_frame == 4
    assert label.event_time_ns == pytest.approx(.2) and label.censored is False
    values[1, 3:] = -1
    label = label_future(task, values, start=2)
    assert label.event is False and label.event_frame is None and label.censored is True
    values[1, 2] = 0
    with pytest.raises(ValueError, match="ineligible"):
        label_future(task, values, start=2)


def test_generic_readout_respects_draw_pairing_and_registered_dwell():
    task = parse_task(conjunction(site(2), site(3)))
    paths = np.array([[1., 1., 1., 1., 1.], [-1., -1., -1., -1., -1.]])
    paired = readout_paths(task, np.stack((paths, paths)), initial_core=(0, 0))
    crossed = readout_paths(task, np.stack((paths, paths[::-1])), initial_core=(0, 0))
    np.testing.assert_array_equal(paired["onset_cdf"], np.full(4, .5))
    np.testing.assert_array_equal(crossed["onset_cdf"], np.zeros(4))
    assert paired["event_probability"] == .5 and crossed["event_probability"] == 0.
    np.testing.assert_array_equal(paired["child_onset_cdf"], crossed["child_onset_cdf"])


def test_mixed_dwell_joint_cdf_only_scores_shared_identifiable_onset_leads():
    task = parse_task(conjunction(site(2, dwell=.3), site(3, dwell=.1)))
    late = np.array([[[1., 1., 1., 1., 1.]], [[-1., -1., -1., -1., 1.]]])
    readout = readout_paths(task, late, initial_core=(0, 0))
    np.testing.assert_array_equal(readout["onset_cdf"], np.zeros(3))
    assert readout["event_probability"] == 1.
    values = np.column_stack((np.full((2, 3), -1.), late[:, 0, :]))
    assert label_future(task, values, start=2).event_frame == 7
