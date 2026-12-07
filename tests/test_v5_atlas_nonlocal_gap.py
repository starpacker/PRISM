"""Behavioral guards for the targeted training-only information experiment."""
import numpy as np
import pytest
from scripts import v5_atlas_nonlocal_gap as gap


def test_first_passage_survival_likelihood_is_proper():
    hazard=np.full((2,49),.1)
    pmf=gap.hazard_pmf(hazard)
    assert np.allclose(pmf.sum(axis=1),1)
    assert pmf[0,0]==pytest.approx(.1)
    assert pmf[0,-1]==pytest.approx(.9**49)
    nll,brier=gap.risks(pmf,np.array([1,50]))
    assert np.allclose(nll,[-np.log(.1),-49*np.log(.9)])
    assert brier.shape==(2,)


def test_circular_state_budget_and_reduced_memory_are_real():
    theta=np.linspace(-1,1,21); aux=np.linspace(.3,.7,21)
    a=gap.layout_features(theta,aux,'A')
    c=gap.layout_features(theta,aux,'C')
    d=gap.layout_features(theta,aux,'D')
    assert a.shape==c.shape==d.shape==(58,)
    assert np.array_equal(c,d)
    changed=theta.copy();changed[:7]+=1
    assert np.array_equal(c,gap.layout_features(changed,aux,'C'))
    assert not np.array_equal(a,gap.layout_features(changed,aux,'A'))
    assert gap.state_bytes('A')==gap.state_bytes('C')==gap.state_bytes('D')==336
    assert gap.state_bytes('B')==224
    with pytest.raises(ValueError):gap.layout_features(np.r_[theta,0],aux,'C')


def test_outer_groups_never_cross_and_folds_reproducible():
    clusters=np.repeat([f'c{i}' for i in range(30)],3)
    f=gap.group_folds(clusters,5,7)
    assert np.array_equal(f,gap.group_folds(clusters,5,7))
    for c in set(clusters):assert len(set(f[clusters==c]))==1
    assert set(f)==set(range(5))


def test_regions_must_be_physically_distinct_and_exact_size():
    candidate=dict(residues=[20,21],centroid=[0,0,0],distance_nm=.6,seq_sep=20)
    same=dict(residues=[22,23],centroid=[.1,0,0],distance_nm=.61,seq_sep=22)
    far=dict(residues=[50,51],centroid=[.7,0,0],distance_nm=.65,seq_sep=35)
    xyz={20:np.array([0,0,0]),21:np.array([0,.1,0]),22:np.array([.1,0,0]),23:np.array([.1,.1,0]),50:np.array([.7,0,0]),51:np.array([.7,.1,0])}
    assert not gap.valid_match(candidate,same,xyz)
    assert gap.valid_match(candidate,far,xyz)
    assert not gap.valid_match(candidate,{**far,'residues':[50]},xyz)


def test_future_mutation_does_not_change_prefix_features():
    theta=np.linspace(-1,1,71);d=np.linspace(.3,.8,71)
    x=gap.layout_features(theta[:21],d[:21],'C')
    theta[21:]=100;d[21:]=100
    assert np.array_equal(x,gap.layout_features(theta[:21],d[:21],'C'))


def test_insufficient_controls_never_become_a_positive_decision():
    good=dict(passed=True);bad=dict(passed=False)
    assert gap.scientific_decision(True,False,good,good,good)=='INSUFFICIENT_COVERAGE_OR_CONTROLS'
    assert gap.scientific_decision(True,True,bad,good,good)=='NO_DEMONSTRATED_INFORMATION_GAP'
    assert gap.scientific_decision(True,True,good,good,bad)=='GAIN_NOT_REGION_SPECIFIC'
    assert gap.scientific_decision(True,True,good,good,good)=='REPRESENTATION_CANDIDATE_FOUND'


def test_sealed_and_nontraining_sources_rejected():
    good=dict(split='train',cluster='c1',system='1abc_A',replica=1,track='train')
    gap.assert_train(good,set(),set())
    for row in [{**good,'split':'test'},{**good,'replica':2}]:
        with pytest.raises(ValueError):gap.assert_train(row,set(),set())
    with pytest.raises(ValueError):gap.assert_train(good,{'c1'},set())
    with pytest.raises(ValueError):gap.assert_train(good,set(),{'1abc'})


def test_hazard_rows_stop_at_event_and_keep_survivor_exposure():
    x=np.array([[10.,0.],[20.,0.]])
    design,y,weights,owners=gap.hazard_rows(x,np.array([2,50]),np.array(['a','b']))
    assert len(y)==51
    assert np.array_equal(np.flatnonzero(y),[1])
    assert (owners==0).sum()==2 and (owners==1).sum()==49
    # Likelihood contributions within a window use the same weight: no event-time weighting.
    assert np.all(weights[owners==0]==weights[0])
    assert weights[0]==pytest.approx(weights[-1])
    assert set(design[:,0])=={10.,20.}


def test_static_contacts_use_cartesian_atom_pairs():
    a=np.array([[0,0,0],[1,0,0]],float)
    b=np.array([[0,0,0],[0,.1,0],[1,.1,0]],float)
    assert gap.static_contact_count(a,b)==3


def test_fold_fitted_hazard_produces_normalized_heldout_distribution():
    from scripts.v5_atlas_nonlocal_gap_models import fit_hazard,predict_hazard
    from threadpoolctl import threadpool_limits
    x=np.array([[0.],[1.],[2.],[3.],[4.],[5.]])
    t=np.array([1,50,4,50,3,50]);c=np.array(['a','a','b','b','c','c'])
    with threadpool_limits(limits=1):
        model=fit_hazard(x,t,c,dict(kind='logistic',C=.1,max_iter=400))
        p=predict_hazard(model,np.array([[.2],[1.2]]))
    assert p.shape==(2,50) and np.all(p>0)
    assert np.allclose(p.sum(axis=1),1)


def test_prediction_coverage_counts_missing_identities_not_nonempty_archive():
    from scripts.v5_atlas_nonlocal_gap_evaluate import prediction_coverage
    expected=[dict(system='1abc_A',query='q',origin=i,replica=1) for i in [20,91]]
    row=dict(**expected[0],predictions={'A':np.full(50,.02).tolist()})
    counts=prediction_coverage([row],expected,['A'])
    assert counts['missing_origins']==1
    assert not counts['complete']
    assert prediction_coverage([row],[expected[0]],['A'])['complete']


def test_fitting_cap_is_checked_independently_of_absolute_deadline(monkeypatch):
    from scripts import v5_atlas_nonlocal_gap_models as models
    monkeypatch.setattr(models.g,'check_budget',lambda: None)
    from scripts.v5_atlas_nonlocal_gap_models import check_fit_budget
    check_fit_budget(start=10.,now=3609.)
    with pytest.raises(TimeoutError):check_fit_budget(start=10.,now=3610.)


def test_replay_can_use_a_fresh_output_directory(tmp_path):
    import os,subprocess,sys
    env=dict(os.environ,PRISM_ATLAS_GAP_OUTPUT=str(tmp_path/'fresh'))
    found=subprocess.check_output([sys.executable,'-c','from scripts.v5_atlas_nonlocal_gap import BASE; print(BASE)'],env=env,text=True).strip()
    assert found==str(tmp_path/'fresh')
