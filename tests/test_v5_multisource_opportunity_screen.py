import numpy as np
import pytest
from scripts.v5_multisource_opportunity_screen import step_ns, dwell_samples, competing_event, clock_segments, prioritize, source_allowed


def test_cross_dataset_units_and_physical_dwell():
    assert step_ns(100,'ps')==.1
    assert step_ns(1,'ns')==1
    assert step_ns(200,'ps')==.2
    assert dwell_samples(2,1)==3
    with pytest.raises(ValueError):step_ns(0,'ns')
    with pytest.raises(ValueError):dwell_samples(.5,1)


def test_competing_first_and_simultaneous():
    a=np.array([0,0,0,.5,.5,.5,0,0,0]);b=np.zeros(9)
    r=competing_event(a,b,2,6,3,.25)
    assert r['category']=='REGION_A_FIRST' and r['onsets']==[1,None]
    assert r['recovery']=='RECOVERED'
    assert competing_event(a,a,2,6,3,.25)['category']=='SIMULTANEOUS'


def test_competing_censoring_missing_and_origin_eligibility():
    z=np.zeros(9)
    assert competing_event(z,z,2,6,3,.25)['category']=='CENSORED'
    bad=z.copy();bad[4]=np.nan
    assert competing_event(bad,z,2,6,3,.25)['category']=='UNRESOLVED'
    bad=z.copy();bad[2]=.5
    assert competing_event(bad,z,2,6,3,.25)['eligible'] is False
    assert competing_event(z,z,2,10,3,.25)['category']=='UNRESOLVED'


def test_clock_ambiguity_and_missing_identity_split_segments():
    records=[dict(index=i,times=[i*200],identity_verified=True) for i in range(5)]
    records[2]['times']=[400,999]
    assert clock_segments(records,200)==[[0,1],[3,4]]
    records[2]['times']=[400];records[2]['identity_verified']=False
    assert clock_segments(records,200)==[[0,1],[3,4]]


def test_prioritization_rejects_predictive_scores_and_no_admit():
    with pytest.raises(ValueError):prioritize([dict(id='x',status='ADMIT')])
    with pytest.raises(ValueError):prioritize([dict(id='x',status='COVERAGE_ONLY',brier=.1)])
    entries=[dict(id=str(i),status='ELIGIBLE_AS_PROPAGATOR_STRESS_TEST',rank_features=[1,2,3]) for i in range(5)]
    assert len(prioritize(entries))==3
    assert prioritize(list(reversed(entries)))==prioritize(entries)


def test_roles_sealed_components_and_replica_number_not_independence():
    assert source_allowed(dict(cluster='a',system='1abc_A',split='validation'),{'b'},{'2xyz'})
    assert not source_allowed(dict(cluster='a',system='1abc_A',split='test'),set(),set())
    assert not source_allowed(dict(cluster='a',system='1abc_A',split='train'),{'a'},set())
    assert not source_allowed(dict(cluster='a',system='1abc_A',split='train'),set(),{'1abc'})


def test_paired_labels_preserve_censored_delays_and_simultaneity():
    from scripts.v5_multisource_opportunity_screen import paired_outcome
    assert paired_outcome(10,20)['delay_ns']==1
    assert paired_outcome(10,20)['and_onset']==20
    assert paired_outcome(10,None)['or_onset']==10
    assert paired_outcome(10,None)['and_onset'] is None
    assert paired_outcome(10,None)['delay_ns'] is None
    assert paired_outcome(10,10)['order']=='SIMULTANEOUS'
    with pytest.raises(ValueError):paired_outcome(50,None)


def test_repeated_origin_rows_are_not_independent_replica_evidence():
    from scripts.v5_multisource_opportunity_screen import _label_summary
    row=dict(track='train',system='1abc_A',cluster='a',replica=1,query='q',origin=2,event_lead=3)
    r=_label_summary([row,row])['train']
    assert r['deduplicated_event_keys']==1
    assert r['source_records']==1
    assert r['independent_mother_sources'] is None and r['effective_sample_size'] is None


def test_duplicate_index_records_cannot_become_two_valid_clock_segments():
    records=[dict(index=0,times=[0],identity_verified=True),dict(index=1,times=[200],identity_verified=True),
             dict(index=1,times=[999],identity_verified=True),dict(index=2,times=[400],identity_verified=True)]
    assert clock_segments(records,200)==[[0],[2]]
