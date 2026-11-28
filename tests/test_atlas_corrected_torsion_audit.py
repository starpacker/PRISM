import pytest

from scripts import v2_audit_atlas_physical_torsion as audit


def test_independent_control_check_requires_the_matched_seeded_var():
    identity = dict(track="validation_protein", cluster="g", system="s", replica=1,
                    family="T02", kind="psi", query="q", origin=20)
    study = dict(identity, scores={"persistence": .4}, seeded={"target_history_var": [.2, .3, .1]})
    reference = dict(identity, matched=True, scores={"persistence": .4},
                     common_var_seeded=[.2, .3, .1], var_seeded=[.3, .3, .3])
    assert audit.check_controls({"rows": [study]}, [reference])["max_var_delta"] == 0.
    with pytest.raises(ValueError, match="corrected native control mismatch"):
        audit.check_controls({"rows": [study]}, [dict(reference, common_var_seeded=reference["var_seeded"])])


def test_audit_detects_candidate_score_changes_in_unaffected_tasks():
    def record(family, value):
        return dict(track="validation_protein", cluster="g", system="s", replica=1, family=family,
                    query=family, origin=20, trials={"T02": "a", "T04": "b"}, candidate_scores=[[value]])

    parent = {"rows": [record("T02", .1), record("T04", .2)]}
    result = audit.check_changes(parent, {"rows": [record("T02", .3), record("T04", .2)]}, False)
    assert result["changed_candidate_seed_scores"]["T02"] == 1
    with pytest.raises(ValueError, match="unexpected physical scope"):
        audit.check_changes(parent, {"rows": [record("T02", .3), record("T04", .4)]}, False)
