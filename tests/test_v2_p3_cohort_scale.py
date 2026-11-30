import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def scale():
    sys.path.insert(0, str(ROOT / 'scripts'))
    import v2_p3_cohort_scale as mod
    return mod


def test_spearman_extremes(scale):
    a = np.array([3., 2., 1., 0.])
    assert scale.spearman(a, a) == pytest.approx(1.)
    assert scale.spearman(a, -a) == pytest.approx(-1.)
    perm = np.array([0., 1., 3., 2.])
    assert scale.spearman(perm, perm) == pytest.approx(1.)


def test_windows_do_not_overlap(scale):
    # Same frozen protocol as the parent P4 pilot: 27-frame spacing over a 10-frame horizon.
    cfg = scale.CONFIG
    spans = list(range(cfg['observations_ns'], cfg['frames']-cfg['horizon'], cfg['spacing_frames']))
    assert len(spans) == 9
    assert all(b-a >= cfg['horizon'] for a, b in zip(spans, spans[1:]))


def test_frozen_artifacts_agree(scale):
    dest = ROOT / 'results/v2/p3'
    cfg = json.loads((dest / 'mdcath_cohort_scale_config.json').read_bytes())
    raw = json.loads((dest / 'mdcath_cohort_scale_raw.json').read_bytes())
    assert cfg['library'] == [[], [0], [1], [2], [3],
                              [0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]
    assert cfg['spacing_frames'] == 27 and cfg['folds'] == 5
    assert len({r['system'] for r in raw['train']}) == cfg['cohort']['train']
    assert len({r['system'] for r in raw['validation']}) == cfg['cohort']['validation']
    assert all(len(r['scores']) == 11 for r in raw['train'] + raw['validation'])
    starts = [r['start'] for r in raw['validation'] if r['system'] == raw['validation'][0]['system']
              and r['task'] == 0]
    assert all(b-a >= cfg['horizon'] for a, b in zip(sorted(starts), sorted(starts)[1:]))


def test_cohorts_are_disjoint(scale):
    dest = ROOT / 'results/v2/p3'
    raw = json.loads((dest / 'mdcath_cohort_scale_raw.json').read_bytes())
    train = {r['system'] for r in raw['train']}
    validation = {r['system'] for r in raw['validation']}
    assert not train & validation
