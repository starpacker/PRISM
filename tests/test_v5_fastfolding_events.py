import numpy as np
import pytest
from prism.v2.fastfolding_events import extract_episodes


def test_known_transition_and_right_censor():
    r = extract_episodes([0,0,-1,-1,1,1,1,-1], 2)
    assert r['episodes'] == [dict(source=0, target=1, departure=2, arrival=4, confirmed=5, path_frames=2)]
    assert r['right_censored'] == dict(source=1, departure=7, end=8)


def test_recrossing_and_same_state_return():
    r = extract_episodes([0,0,1,0,0,-1,1,1], 2)
    assert len(r['episodes']) == 1
    assert r['episodes'][0]['departure'] == 5
    assert r['episodes'][0]['arrival'] == 6


def test_invalid_frame_breaks_independence():
    r = extract_episodes([0,0,-2,1,1], 2)
    assert r['episodes'] == []
    assert r['gap_censored'] == [dict(source=0, departure=2, end=2)]
    assert r['left_unresolved_frames'] == 0


def test_no_qualified_origin_is_unresolved():
    r = extract_episodes([-1,0,1,-1], 2)
    assert r['episodes'] == []
    assert r['left_unresolved_frames'] == 4
    assert r['right_censored'] is None


def test_nonoverlapping_alternating_episodes():
    r = extract_episodes([0,0,1,1,0,0,1,1], 2)
    assert [(e['departure'], e['arrival']) for e in r['episodes']] == [(2,2),(4,4),(6,6)]


@pytest.mark.parametrize('labels,dwell', [([0],0),([0],1.5),([3],1),([np.nan],1),([[0]],1)])
def test_bad_inputs_rejected(labels, dwell):
    with pytest.raises(ValueError):
        extract_episodes(labels, dwell)
