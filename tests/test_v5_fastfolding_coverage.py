import pytest
from scripts.v5_fastfolding_event_audit import assemble_coverage


def records():
    source={'name':{'n_frames':10,'n_residues':4}}
    integrity={'trajectories':[dict(trajectory='name',integrity_status='NO_DETECTED_FAILURE_WITH_SAMPLED_SOURCE_CORRESPONDENCE',recorded_hash_matches=True,reference_matches_provenance=True)]}
    clock={'trajectories':[dict(trajectory='name',physical_clock_status='NO_VERIFIED_LOCAL_TIMESTAMP_LINK',verified_full_duration_ps=None)]}
    return source,integrity,clock


def test_unknown_clock_never_becomes_zero_events():
    rows,proteins,candidates=assemble_coverage(*records())
    assert rows[0]['folded_to_unfolded'] is None
    assert rows[0]['independent_transition_episodes'] is None
    assert rows[0]['valid_physical_duration_ps'] is None
    assert len(proteins)==1 and len(candidates)==5
    assert {r['status'] for r in candidates}=={'INVALID_PHYSICAL_CLOCK'}


def test_partial_integrity_audit_is_rejected():
    source,integrity,clock=records();integrity['trajectories']=[]
    with pytest.raises(ValueError,match='complete'):assemble_coverage(source,integrity,clock)


def test_hash_failure_overrides_clock_status():
    source,integrity,clock=records();integrity['trajectories'][0]['recorded_hash_matches']=False
    _,_,candidates=assemble_coverage(source,integrity,clock)
    assert {r['status'] for r in candidates}=={'DATA_INTEGRITY_FAILURE'}


def test_resolved_clock_cannot_be_silently_skipped():
    source,integrity,clock=records();clock['trajectories'][0]['verified_full_duration_ps']=1800
    with pytest.raises(ValueError,match='Resolved'):assemble_coverage(source,integrity,clock)


def test_empty_contact_observable_exports_null_not_nonstandard_nan():
    import json
    from scripts.v5_fastfolding_subset_events import json_safe
    result=json_safe({'regional_q':[[float('nan'),.2]],'count':0})
    assert result=={'regional_q':[[None,.2]],'count':0}
    assert 'NaN' not in json.dumps(result,allow_nan=False)


def test_coverage_command_keeps_inputs_and_censored_branch_records(tmp_path,monkeypatch):
    import json,hashlib
    from pathlib import Path
    from scripts.v5_fastfolding_event_audit import main
    monkeypatch.chdir(tmp_path)
    base=Path('results/v5/fastfolding_events');base.mkdir(parents=True)
    sources,integrity,clock=records()
    def save(name,value):
        path=base/(name+'.json');path.write_text(json.dumps(value));return path
    Path('results/v5/fastfolding_audit_v1.json').write_text(json.dumps(sources))
    save('integrity_v1',integrity);save('clock_inventory_v1',clock)
    screen=save('static_screen_v1',dict(complete=True,trajectories=[dict(sealed_members=[])]))
    save('source_roles_v1',dict(screen_sha256=hashlib.sha256(screen.read_bytes()).hexdigest()))
    save('spec_v1',{})
    save('native_inventory_v1',dict(trajectories=[dict(trajectory='name',status='EXACT_STATIC_SEQUENCE_MATCH')]))
    save('subset_events_v1',dict(windows=[dict(trajectory='name',status='VERIFIED_CLOCK_SUBSET',labels=[0,0],duration_ps=200,
         episodes=dict(episodes=[],right_censored={}),dwell_runs=[],transition_path_times_ps=[],folded_to_unfolded=0,unfolded_to_folded=0,
         observables=dict(regional_q=[[0,0,0],[0,0,0]]),pathways=[dict(initial_target_bin=[0,6],competing_entry='UNRESOLVED',order='UNRESOLVED',censoring='right')])]))
    main()
    out=json.loads((base/'coverage_v1.json').read_text())
    row=out['trajectories'][0]
    assert row['physical_clock_status']=='PARTIAL_VERIFIED_CLOCK_FULL_SOURCE_UNRESOLVED'
    assert row['valid_physical_duration_ps'] is None
    assert row['verified_subset']['comparable_target_branch_records']['0,6']['censoring_counts']=={'right':1}
    assert str(screen) in out['input_sha256']
