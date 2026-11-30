"""Tests for the event-level P3 selectability study.

The frozen protocol is: the already-frozen T11 first-passage event (mass-weighted
Rg, direction above, two-frame dwell, 10 ns horizon, pooled training quantile
0.75) scored by the two-frame onset CDF, on every independent 320 K replica of
the frozen 60/20 cohort.  Nothing here re-reads a trajectory; the tests check
the event algebra and that the frozen artifacts agree with each other.
"""
import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'results/v2/p3'
STEM = 'mdcath_event_selectability'


def _read(name):
    return json.loads((DEST / name).read_bytes())


def _sha(name):
    return sha256((DEST / name).read_bytes()).hexdigest()


def _module():
    sys.path.insert(0, str(ROOT / 'scripts'))
    import v2_p3_event_selectability as mod
    return mod


def test_onset_cdf_needs_two_consecutive_frames():
    mod = _module()
    # frames 2,3 above -> dwell starts at future index 2
    cdf = mod.onset_cdf(np.array([[0., 0., 1., 1., 0., 1., 1.]]), 0.5)
    assert cdf.shape == (6,)
    np.testing.assert_allclose(cdf, [0, 0, 1, 1, 1, 1])
    # a single above frame is not a completed dwell
    np.testing.assert_allclose(mod.onset_cdf(np.array([[1., 0., 0., 0.]]), 0.5), [0, 0, 0])
    # above is strict: a frame equal to the threshold does not count
    np.testing.assert_allclose(mod.onset_cdf(np.array([[1., 1., 1.]]), 1.0), [0, 0])


def test_cover_bracket_and_risk_set():
    mod = _module()
    cfg = dict(horizon=10, history_lengths=[1, 2, 4, 8],
               event=dict(direction='above', dwell_frames=2),
               window_starts=[2, 4, 10, 20])
    rg = np.zeros(40)
    rg[2] = 1.5              # start 2 is already in the event state -> never at risk
    rg[5] = rg[6] = 1.5      # start 4: dwell at future index 0 -> lead 1
    rg[13] = rg[14] = 1.5    # start 10: dwell starts at frame 13 -> lead 3
    values = {'2k0mA00': dict(rg=rg, n_ca=8)}
    rows = mod.cover(values, ['2k0mA00'], {'2k0mA00': 1.0}, cfg)['2k0mA00']
    assert rows['at_risk'] == 3 and rows['events'] == 2
    assert set(rows['windows']) == {4, 10, 20}
    lead, truth = rows['windows'][4]
    assert lead == 1
    assert truth.tolist() == [1] * 9
    lead, truth = rows['windows'][10]
    assert lead == 3
    assert truth.tolist() == [0, 0, 1, 1, 1, 1, 1, 1, 1]
    lead, truth = rows['windows'][20]
    assert lead is None
    assert truth.tolist() == [0] * 9


def test_frozen_config_and_coverage_agree():
    cfg = _read(f'{STEM}_config.json')
    cov = _read(f'{STEM}_coverage.json')
    raw = _read(f'{STEM}_raw.json')
    digest = _sha(f'{STEM}_config.json')
    assert cov['config_sha256'] == digest
    assert raw['config_sha256'] == digest
    # exactly one quantile, the frozen T11 one; the event definition is untouched
    assert cfg['event']['quantile_candidates'] == [0.75]
    assert raw['chosen_quantile'] == 0.75
    assert cfg['event']['dwell_frames'] == 2 and cfg['horizon'] == 10
    assert cfg['window_starts'] == [16, 43, 70, 97, 124, 151, 178, 205, 232]
    assert all(b - a >= cfg['horizon']
               for a, b in zip(cfg['window_starts'], cfg['window_starts'][1:]))


def test_replicas_are_independent_and_complete():
    cfg = _read(f'{STEM}_config.json')
    cov = _read(f'{STEM}_coverage.json')
    for fold, n in (('train', 290), ('validation', 99)):
        recs = cfg['cohort_records'][fold]
        assert len(recs) == n
        per = {}
        for r in recs:
            per.setdefault(r['system'], set()).add(r['replica'])
        assert set(per) == set(cfg['proteins'][fold])
        assert all(4 <= len(rs) <= 5 for rs in per.values())
        assert len(cov['training_rows' if fold == 'train' else 'validation_rows']) == n


def test_threshold_rule_is_shared_and_static():
    cfg = _read(f'{STEM}_config.json')
    cov = _read(f'{STEM}_coverage.json')
    n_ca = {(r['system'], r['replica']): r['n_residues']
            for fold in ('train', 'validation') for r in cfg['cohort_records'][fold]}
    scale = cov['training_scale_nm']
    for row in cov['training_rows'] + cov['validation_rows']:
        expected = scale * n_ca[(row['system'], row['replica'])]**(1 / 3)
        assert row['threshold_nm'] == expected
    # one threshold per protein: topology only, never the replica's own trajectory
    per_protein = {}
    for row in cov['training_rows'] + cov['validation_rows']:
        per_protein.setdefault(row['system'], set()).add(row['threshold_nm'])
    assert all(len(v) == 1 for v in per_protein.values())


def test_counts_are_internally_consistent():
    cov = _read(f'{STEM}_coverage.json')
    raw = _read(f'{STEM}_raw.json')
    guard = _read(f'{STEM}_config.json')['coverage_guard']
    train_at = sum(r['at_risk'] for r in cov['training_rows'])
    train_ev = sum(r['events'] for r in cov['training_rows'])
    val_at = sum(r['at_risk'] for r in cov['validation_rows'])
    val_ev = sum(r['events'] for r in cov['validation_rows'])
    assert train_at >= guard['train_at_risk_min'] and train_ev >= guard['train_events_min']
    assert val_at >= guard['validation_at_risk_min'] and val_ev >= guard['validation_events_min']
    assert raw['validation_coverage'] == dict(at_risk=val_at, events=val_ev, insufficient=False)
    assert len(raw['windows']) == train_at + val_at
    assert len(raw['training']) == train_at * 2 * 4 * 11
    assert len(raw['validation']) == val_at * 2 * 4 * 11
    assert raw['failures'] == []


def test_split_windows_disjoint_and_truth_brackets():
    cfg = _read(f'{STEM}_config.json')
    raw = _read(f'{STEM}_raw.json')
    train = {w['system'] for w in raw['windows'] if w['split'] == 'train'}
    validation = {w['system'] for w in raw['windows'] if w['split'] == 'validation'}
    # windows exist only for at-risk starts, so a few proteins never appear; the
    # cohorts themselves must still be disjoint at the protein level
    assert train <= set(cfg['proteins']['train'])
    assert validation <= set(cfg['proteins']['validation'])
    assert not set(cfg['proteins']['train']) & set(cfg['proteins']['validation'])
    assert not train & validation
    leads = np.arange(1, cfg['horizon'])
    for w in raw['windows']:
        truth = np.array(w['truth'], dtype=int)
        assert len(truth) == cfg['horizon'] - 1
        if w['event_lead'] is None:
            assert truth.tolist() == [0] * (cfg['horizon'] - 1)
        else:
            assert 1 <= w['event_lead'] <= cfg['horizon'] - 1
            assert truth.tolist() == (leads >= w['event_lead']).astype(int).tolist()


def test_analysis_matches_frozen_inputs():
    analysis = _read(f'{STEM}_analysis.json')
    assert analysis['source_sha256'] == _sha(f'{STEM}_raw.json')
    assert analysis['config_sha256'] == _sha(f'{STEM}_config.json')
    assert set(analysis['per_task']) == {'0', '1'}
    for q in ('0', '1'):
        per = analysis['per_task'][q]
        assert set(per) == {'train', 'validation', 'transfer', 'baseline'}
        assert per['baseline']['cell'].endswith(':none')
        for split in ('train', 'validation'):
            assert per[split]['windows'] > 0
            assert per[split]['oracle']['per_window_gain'] >= 0