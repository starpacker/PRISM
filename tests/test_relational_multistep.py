import numpy as np
import pytest
from prism.v2.relational_dynamics import RelationalDynamics,KINDS,FEATURE_COUNT,generate_paths
from scripts.v2_train_relational_multistep import adjust, path_loss, event_loss


def test_calibration_preserves_anchor_and_isolates_message_and_noise_coordinates():
    rng=np.random.default_rng(41)
    model=RelationalDynamics(*(rng.normal(scale=.05,size=shape) for shape in (
        FEATURE_COUNT,(len(KINDS),FEATURE_COUNT),FEATURE_COUNT,(len(KINDS),FEATURE_COUNT))))
    a=generate_paths(model,['torsion'],[[3.12,.9]],[-2.9],seed=42,draws=3,steps=6)
    for msg in (0.,1.,2.):
        np.testing.assert_array_equal(a,generate_paths(adjust(model,1.,msg),['torsion'],[[3.12,.9]],[-2.9],seed=42,draws=3,steps=6))
    assert not np.allclose(a,generate_paths(adjust(model,.7,1.),['torsion'],[[3.12,.9]],[-2.9],seed=42,draws=3,steps=6))


def test_multilead_proper_scores_and_original_onset_definition():
    truth=np.array([[.8,.8,.4,.4]])
    paths=np.stack((truth,truth),axis=1)
    np.testing.assert_allclose(path_loss('distance',paths,truth,[.8]),0.)
    np.testing.assert_allclose(event_loss('T11',paths,truth,['below'],[.5],[2],[-1]),0.)
    shifted=np.zeros_like(paths)+.6
    assert event_loss('T11',shifted,truth,['below'],[.5],[2],[-1])[0] == pytest.approx(1/3)


def test_exact_threshold_is_outside_original_contact_state():
    truth=np.array([[.6,.6,.6,.6]])
    paths=np.full((1,2,4),.5)
    result=event_loss('T04',paths,truth,['below'],[.5],[1],[-1])
    np.testing.assert_array_equal(result,[0.])


def test_sparse_risk_stratum_uses_unique_windows_and_labels_only_eligible_members():
    from scripts.v2_train_relational_multistep import sample_slots
    result=sample_slots(np.random.default_rng(7),[(i,i%6==0) for i in range(20)],12)
    assert len(result)==len(set(i for i,score in result))==12
    assert {i for i,score in result if score}=={0,6,12,18}
