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


def test_dssp_hash_is_content_stable_across_object_and_fixed_strings():
    a=np.array([[b'H',b'E'],[b'C',b' ']],dtype=object)
    assert f.dssp_digest(a)==f.dssp_digest(a.astype('S1'))


def test_prefix_features_are_nested_and_reject_future_frames():
    from scripts.v5_final_feasibility_models import prefix_features
    static=dict(reference_ca=np.array([[i*.1,0,0] for i in range(15)]),A=list(range(6)),B=list(range(9,15)),codes=np.array(['H']*6+['C']*3+['E']*6),typeA='H',typeB='E')
    coords=np.stack([static['reference_ca']]*3);dssp=np.array([[b'H']*6+[b'C']*3+[b'E']*6]*3)
    features=prefix_features(coords,dssp,static)
    assert [len(features[a]) for a in ('A','B','C','E')]==[28,46,82,130]
    assert np.array_equal(features['A'],features['B'][:28])
    assert np.array_equal(features['B'],features['C'][:46])
    assert np.array_equal(features['C'],features['E'][:82])
    with pytest.raises(ValueError):prefix_features(np.r_[coords,coords[:1]],np.r_[dssp,dssp[:1]],static)


def test_joint_hazard_training_rows_stop_at_first_cause():
    from scripts.v5_final_feasibility_models import risk_rows
    x=np.zeros((2,3));design,y,weights,owner=risk_rows(x,np.array([28,42]),np.array(['a','b']))
    assert len(y)==15 and y[0]==3 and not y[1:].any()
    assert (owner==0).sum()==1 and (owner==1).sum()==14
    assert weights[0]==pytest.approx(weights[-1])


def test_ineligible_initial_state_is_not_an_unknown_future():
    ineligible=f.label(np.ones(20),np.zeros(20),2)
    unknown=f.label(np.r_[np.zeros(5),np.nan,np.zeros(14)],np.zeros(20),2)
    counts=f.exposure_accounting([ineligible,unknown])
    assert counts['initial_state_ineligible']==1
    assert counts['genuinely_unresolved']==1
    assert counts['complete_eligible']==0
