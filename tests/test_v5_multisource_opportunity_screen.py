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


def test_registry_keeps_unknown_metrics_and_unresolved_outcomes_separate():
    from scripts.v5_multisource_registry import candidate,validate_registry
    r=candidate('unknown','FastFolding','x','q','q','d',{},'INVALID_PHYSICAL_CLOCK','no clock',horizon=None)
    assert r['eligible_protein_clusters'] is None and r['positive_events'] is None
    assert r['prediction_horizon_ns'] is None
    r=candidate('x','mdCATH','x','q','q','d',dict(eligible_origins=10,positive_events=3,unresolved_origins=2),'COVERAGE_ONLY','partial')
    assert r['negative_events']==5 and r['censored_or_unresolved_origins']==2
    validate_registry([r])


def test_stress_test_coverage_alone_cannot_advance_primary_roadmap():
    from scripts.v5_multisource_registry import candidate,scientific_decision
    r=candidate('x','ATLAS','x','q','q','d',dict(eligible_origins=100,positive_events=60,clusters=20),'ELIGIBLE_AS_PROPAGATOR_STRESS_TEST','coverage',role='propagator_stress_test')
    outcome,primary,stress=scientific_decision([r])
    assert outcome=='NO_ELIGIBLE_TASK' and primary==[] and len(stress)==1
    r['status']='COVERAGE_ONLY'
    assert scientific_decision([r])[0]=='PARTIAL_OPPORTUNITY'


def test_representation_candidate_cannot_be_hidden_by_higher_stress_rank():
    from scripts.v5_multisource_registry import candidate,scientific_decision
    rows=[candidate(str(i),'ATLAS','x','q','q','d',dict(clusters=100+i),'ELIGIBLE_AS_PROPAGATOR_STRESS_TEST','covered',role='propagator_stress_test') for i in range(4)]
    rows.append(candidate('repr','ATLAS','x','q','q','d',dict(clusters=10),'ELIGIBLE_FOR_GAP_TEST','covered'))
    rows[-1]['representation_eligibility_certificate']={k:True for k in ('clock','independence','coverage','target_expressiveness','auxiliary_expressiveness','target_history_control','equal_budget_control','wrong_region_control')}
    rows[-1]['representation_eligibility_certificate']['evidence_reference']='synthetic_unit_fixture_not_real_admission'
    outcome,primary,_=scientific_decision(rows)
    assert outcome=='GO_TO_GOAL_4_2' and len(primary)==1


def test_recovery_landmark_uses_observed_confirmation_and_variable_followup():
    from scripts.v5_multisource_registry import recovery_landmark
    r=recovery_landmark(2,[1,None],3,16)
    assert r==dict(landmark_ns=5,administrative_end_ns=18,followup_ns=13,permitted_history_indices=[3,4,5])
    with pytest.raises(ValueError):recovery_landmark(2,[None,None],3,16)


def test_registry_exports_heterogeneous_scope_fields_without_partial_publish(tmp_path):
    import csv,json
    from scripts.v5_multisource_registry import candidate,write_registry
    a=candidate('a','ATLAS','x','q','q','d',{},'COVERAGE_ONLY','partial')
    b={**a,'id':'b','horizon_rule':'variable landmark followup','recovery_landmark_records':[{'followup_ns':3}]}
    path=tmp_path/'registry.csv';write_registry([a,b],path)
    rows=list(csv.DictReader(path.open()))
    assert rows[0]['horizon_rule']=='null'
    assert json.loads(rows[1]['recovery_landmark_records'])==[{'followup_ns':3}]
    assert not (tmp_path/'registry.csv.tmp').exists()


def test_fastfolding_recovery_requires_training_primary_and_evaluation_cln():
    from scripts.v5_multisource_fastfolding_recovery import verify_roles
    roles=[dict(trajectory='1FME-1-protein',role='train_development'),dict(trajectory='CLN025-0-protein',role='coverage_evaluation')]
    verify_roles(roles)
    roles[0]['role']='coverage_evaluation'
    with pytest.raises(ValueError):verify_roles(roles)


def test_gap_test_status_without_prerequisite_certificate_cannot_trigger_go():
    from scripts.v5_multisource_registry import candidate,scientific_decision
    row=candidate('x','ATLAS','x','q','q','d',dict(clusters=10,eligible_origins=100,positive_events=60),'ELIGIBLE_FOR_GAP_TEST','asserted')
    with pytest.raises(ValueError,match='certificate'):scientific_decision([row])


def test_registered_groups_without_risk_are_not_negative_event_groups():
    from scripts.v5_multisource_opportunity_screen import exposure_groups
    records=[dict(system='a',cluster='a',replica=3,temperature_K=320,outcomes=[dict(eligible=False,category='UNRESOLVED')]),
             dict(system='b',cluster='b',replica=3,temperature_K=320,outcomes=[dict(eligible=True,category='CENSORED')]),
             dict(system='c',cluster='c',replica=3,temperature_K=320,outcomes=[dict(eligible=True,category='REGION_A_FIRST')])]
    out=exposure_groups(records,320)
    assert out['eligible_cluster_count']==2 and out['eligible_source_records']==2
    assert out['zero_eligible_origin_clusters']==['a']
    assert out['non_event_bearing_clusters']==['b']
