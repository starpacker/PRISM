import numpy as np
import pytest
from prism.v2.fastfolding_events import extract_episodes


def test_known_transition_and_right_censor():
    r = extract_episodes([0,0,-1,-1,1,1,1,-1], 2)
    assert r['episodes'] == [dict(source=0, target=1, departure=2, arrival=4, confirmed=5, path_frames=2)]
    assert r['right_censored'] == dict(source=1, departure=7, end=8)


def test_recrossing_and_same_state_return():
    r = extract_episodes([0,0,1,0,0,-1,1,1], 2)
    assert len(r['episodes']) == 1
    assert r['episodes'][0]['departure'] == 5
    assert r['episodes'][0]['arrival'] == 6


def test_invalid_frame_breaks_independence():
    r = extract_episodes([0,0,-2,1,1], 2)
    assert r['episodes'] == []
    assert r['gap_censored'] == [dict(source=0, departure=2, end=2)]
    assert r['left_unresolved_frames'] == 0


def test_no_qualified_origin_is_unresolved():
    r = extract_episodes([-1,0,1,-1], 2)
    assert r['episodes'] == []
    assert r['left_unresolved_frames'] == 4
    assert r['right_censored'] is None


def test_nonoverlapping_alternating_episodes():
    r = extract_episodes([0,0,1,1,0,0,1,1], 2)
    assert [(e['departure'], e['arrival']) for e in r['episodes']] == [(2,2),(4,4),(6,6)]


@pytest.mark.parametrize('labels,dwell', [([0],0),([0],1.5),([3],1),([np.nan],1),([[0]],1)])
def test_bad_inputs_rejected(labels, dwell):
    with pytest.raises(ValueError):
        extract_episodes(labels, dwell)


def test_observables_rigid_transform_invariance():
    from prism.v2.fastfolding_events import geometry_observables
    rng = np.random.default_rng(12)
    ref = rng.normal(size=(12,3)) * .3
    rotation = np.array([[0,-1,0],[1,0,0],[0,0,1]])
    x = np.stack([ref, ref @ rotation + 3])
    out = geometry_observables(x, ref)
    np.testing.assert_allclose(out['rmsd_nm'], 0, atol=1e-7)
    for key, value in out.items():
        np.testing.assert_allclose(value[0], value[1], atol=1e-7, equal_nan=True)
    np.testing.assert_allclose(out['q'], 1)
    assert out['regional_q'].shape == (2,3)
    assert out['interregion_q'].shape == (2,3)
    assert out['regional_i_i3_distance_nm'].shape == (2,3)


def test_absent_native_contacts_are_unresolved():
    from prism.v2.fastfolding_events import geometry_observables
    ref = np.arange(30).reshape(10,3).astype(float)
    out = geometry_observables(ref[None], ref)
    assert np.isnan(out['q']).all()
    assert np.isnan(out['regional_q']).all()


def test_rmsd_disallows_reflection_and_matches_rg():
    from prism.v2.fastfolding_events import geometry_observables
    ref = np.random.default_rng(21).normal(size=(12,3))
    mirror = ref * [-1,1,1]
    out = geometry_observables(mirror[None],ref)
    assert out['rmsd_nm'][0] > .1
    assert out['rg_nm'][0] == pytest.approx(np.sqrt(((ref-ref.mean(0))**2).sum(1).mean()))


def test_contact_thresholds_and_regional_masks():
    from prism.v2.fastfolding_events import geometry_observables
    # Twelve residues with unique, collinear positions; all contacts native.
    ref = np.zeros((12,3))
    ref[:,0] = np.arange(12)*.05
    out = geometry_observables(np.stack([ref,ref*1.3]),ref)
    np.testing.assert_allclose(out['q'],[1,0])
    # Each sequence third has only four residues: separation >=4 is absent.
    assert np.isnan(out['regional_q']).all()
    np.testing.assert_allclose(out['interregion_q'],[[1,1,1],[0,0,0]])


@pytest.mark.parametrize('mode', ['nan','shape','small'])
def test_invalid_geometry_rejected(mode):
    from prism.v2.fastfolding_events import geometry_observables
    ref = np.zeros((12,3))
    xyz = ref[None].copy()
    if mode == 'nan': xyz[0,0,0] = np.nan
    elif mode == 'shape': ref = ref[:-1]
    else: xyz,ref = xyz[:,:3],ref[:3]
    with pytest.raises(ValueError): geometry_observables(xyz,ref)


def test_static_cache_rejects_sequence_mutation(tmp_path):
    import hashlib
    import json
    from scripts.v5_fastfolding_static_screen import read_cache
    fasta = tmp_path/'queries.fasta'
    fasta.write_text('>test\nAAAA\n')
    metadata = dict(query_fasta_sha256=hashlib.sha256(fasta.read_bytes()).hexdigest(),
                    proteins=[dict(protein_id='test',sequence_sha256=hashlib.sha256(b'CCCC').hexdigest())])
    (tmp_path/'metadata.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='record mismatch'):
        read_cache(tmp_path)


def test_static_cache_rejects_fasta_mutation(tmp_path):
    import json
    from scripts.v5_fastfolding_static_screen import read_cache
    (tmp_path/'queries.fasta').write_text('>test\nAAAA\n')
    (tmp_path/'metadata.json').write_text(json.dumps(dict(query_fasta_sha256='changed')))
    with pytest.raises(ValueError, match='FASTA changed'):
        read_cache(tmp_path)


def test_registered_basins_and_clock_fail_closed():
    import json
    from pathlib import Path
    from prism.v2.fastfolding_events import basin_labels,physical_dwell_frames
    spec=json.loads((Path(__file__).parents[1]/'results/v5/fastfolding_events/spec_v1.json').read_text())
    np.testing.assert_array_equal(basin_labels([.8,.2,.5,np.nan,.9],[.25,.6,.4,.1,.1],[1,1,1,1,0],spec),[1,0,-1,-2,-2])
    assert physical_dwell_frames(200,spec)==6
    with pytest.raises(ValueError): physical_dwell_frames(None,spec)


def test_ordered_regional_events_keep_ties_and_censoring():
    from prism.v2.fastfolding_events import regional_pathway
    q=np.array([[0,0,0],[.8,0,0],[.9,0,0],[.8,0,.8],[.9,0,.9]])
    r=regional_pathway(q,np.ones(5,dtype=bool),2,.7)
    assert r['order']=='REGION_0_FIRST'
    assert r['formation_frames']==[1,3]
    assert r['competing_entry']=='REGION_0_ONLY'
    tied=regional_pathway(np.ones((3,3)),np.ones(3,dtype=bool),2,.7)
    assert tied['order']=='TIED'
    assert tied['competing_entry']=='BOTH'
    censored=regional_pathway(np.zeros((3,3)),np.ones(3,dtype=bool),2,.7)
    assert censored['order']=='UNRESOLVED'
    assert censored['right_censored'] is True


def test_competing_intermediate_requires_dwell_in_intermediate():
    from prism.v2.fastfolding_events import regional_pathway
    q=np.array([[.8,0,0],[.8,0,0],[0,0,.8],[0,0,.8]])
    r=regional_pathway(q,np.array([0,0,1,1],bool),2,.7)
    assert r['competing_entry']=='REGION_2_ONLY'
    assert r['competing_entry_frame']==2


def test_comparable_target_bins_are_fixed_and_missing_rejected():
    from prism.v2.fastfolding_events import target_bin
    assert target_bin(.12,.23,.05,.1)==(2,2)
    with pytest.raises(ValueError): target_bin(np.nan,.2,.05,.1)


def test_static_reference_histidine_aliases_are_not_unknown(tmp_path):
    from scripts.v5_fastfolding_static_screen import pdb_sequence
    p=tmp_path/'reference.pdb'
    p.write_text(''.join(f'ATOM  {i:5d}  CA  {res} A{i:4d}    {0.:8.3f}{0.:8.3f}{0.:8.3f}\n' for i,res in enumerate(['HSD','HSE','HSP','HID','HIE','HIP','HIS'],1)))
    assert pdb_sequence(p)[0]=='HHHHHHH'


def test_physical_dwell_rejects_five_samples_at_200ps():
    from prism.v2.fastfolding_events import physical_dwell_frames
    n=physical_dwell_frames(200,{'dwell_ps':1000})
    assert (n-1)*200>=1000 and (n-2)*200<1000
    assert extract_episodes([0]*n+[1]*(n-1),n)['episodes']==[]
    assert len(extract_episodes([0]*n+[1]*n,n)['episodes'])==1


def test_censored_unfolded_origin_remains_available_for_regional_events():
    from prism.v2.fastfolding_events import regional_pathway
    result=extract_episodes([0,0,0,0,0,0],2)
    assert result['episodes']==[]
    observation=result['observations'][0]
    assert observation==dict(source=0,origin_confirmed=1,end=6,censoring='right')
    q=np.zeros((6,3));q[2:,0]=.9
    pathway=regional_pathway(q[1:],np.ones(5,bool),2,.7)
    assert pathway['formation_frames'][0]==1
    assert pathway['competing_entry']=='REGION_0_ONLY'


def test_both_and_neither_intermediate_entries_are_retained():
    from prism.v2.fastfolding_events import regional_pathway
    q=np.array([[0,0,0],[0,0,0],[1,0,1],[1,0,1]],float)
    result=regional_pathway(q,np.ones(4,bool),2,.7)
    assert result['intermediate_entry_frames']==dict(REGION_0_ONLY=None,REGION_2_ONLY=None,BOTH=2,NEITHER=0)


def test_first_both_entry_is_not_relabelled_by_later_exclusive_entry():
    from prism.v2.fastfolding_events import regional_pathway
    q=np.array([[1,0,1],[1,0,1],[1,0,0],[1,0,0]],float)
    r=regional_pathway(q,np.ones(4,bool),2,.7)
    assert r['competing_entry']=='BOTH' and r['competing_entry_frame']==0
    assert r['exclusive_entry']=='REGION_0_ONLY' and r['exclusive_entry_frame']==2
