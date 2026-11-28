import numpy as np
import pytest

from prism.v2.operators import atom, distance
from prism.v2.taskspec import Budget, Condition, TaskSpec, Prediction, Protocol
from scripts.v3_atlas_conditional_auxiliary_t04 import event_cdf, eligible_prefix, swap_indices


def task(query, i, direction):
    return TaskSpec(query, distance(atom(resseq=i, name="CA"), atom(resseq=i+4, name="CA"), quantize=-1),
                    Prediction("first_passage", .5, .8, direction, .2, "nm"), Condition(), Budget(), Protocol(.3, .1))


def test_eligibility_uses_strict_opposite_two_latest_prefix_frames():
    q = task("formation", 1, "below")
    assert eligible_prefix(q, [.7, .7, .9, .81])
    assert not eligible_prefix(q, [.7, .7, .8, .81])
    assert not eligible_prefix(q, [.7, .9, .7, .81])
    with pytest.raises(ValueError, match="observed"):
        eligible_prefix(q, [.7, .7, .9, .81, .9])


def test_readout_requires_two_generated_samples_and_ignores_threshold_equality():
    paths = [[.7, .8, .7, .9, .9], [.9, .9, .7, .7, .9], [.9, .9, .9, .7, .7]]
    np.testing.assert_allclose(event_cdf(task("formation", 1, "below"), paths), [0., 0., 1/3, 2/3])


def test_swap_preserves_event_direction_and_changes_contact_region():
    tasks = [task("first formation", 1, "below"), task("first break", 1, "above"),
             task("second formation", 11, "below"), task("second break", 11, "above")]
    assert swap_indices(tasks) == [2, 3, 0, 1]
