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
