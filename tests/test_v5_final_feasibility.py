"""Scientific boundary checks for the final bounded mdCATH question."""
import json
from pathlib import Path
import numpy as np
import pytest
from scripts import v5_final_feasibility as f


def test_static_pair_reproduces_registered_128_domain_selection():
    original=json.load(open('results/benchmark/mdcath_t07_unseen_expansion_v1.config.json'))
    prior=json.load(open('results/v5/multisource_opportunities/mdcath_static_pairs_v1.json'))
    expected={r['system']:r['selected_pair'] for r in prior['domains']}
    assert all(f.select_pair(c['queries'])==expected[c['system']] for c in original['domains'])


def test_three_sample_dwell_last_onset_is14_and_simultaneous_preserved():
    a=np.zeros(20);b=np.zeros(20);a[16:19]=.3;b[16:19]=.3
    out=f.label(a,b,2)
    assert out['category']=='SIMULTANEOUS' and out['onset']==14
    a[:]=0;a[17:]=.3;b[:]=0
    assert f.label(a,b,2)['category']=='CENSORED'


def test_unknown_future_is_not_negative():
    a=np.zeros(20);b=np.zeros(20);a[5]=np.nan
    out=f.label(a,b,2)
    assert out['category']=='UNRESOLVED' and not out['predictive_eligible']


def test_transitive_accession_component_excluded():
    rows=[dict(cluster='x',system='1abcA00',split='train'),dict(cluster='y',system='1abcB00',split='train'),dict(cluster='y',system='2defA00',split='test')]
    allowed=f.allowed_components(rows,set(),set())
    assert not any(allowed)


def test_training_replica_policy_never_opens_reserved_sources():
    f.assert_replica(0);f.assert_replica(1)
    for r in (2,3,4):
        with pytest.raises(ValueError):f.assert_replica(r)


def test_competing_hazards_form_a_proper43_bin_distribution():
    h=np.tile([.7,.1,.15,.05],(2,14,1));p=f.competing_pmf(h)
    assert p.shape==(2,43) and np.allclose(p.sum(1),1)
    assert p[0,0]==pytest.approx(.1) and p[0,14]==pytest.approx(.15)
    assert p[0,42]==pytest.approx(.7**14)
    nll,brier=f.risks(p,[42,28])
    assert nll[0]==pytest.approx(-14*np.log(.7))
    assert nll[1]==pytest.approx(-np.log(.05))
    assert brier.shape==(2,)


def test_mandatory_gate_stops_even_if_other_gates_not_run():
    assert not f.coverage_gate(dict(clusters=100,eligible_origins=1000,A_events=49,B_events=100,A_clusters=20,B_clusters=20,censoring_rate=.5))['passed']
