import numpy as np
from scripts.v5_fastfolding_integrity import audit, ca_records
from scripts.v5_fastfolding_event_inventory import digest


def fixture_source(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    name='synthetic-0-protein'
    source=tmp_path/'source'; (source/'complex').mkdir(parents=True)
    text=''.join(f'ATOM  {i:5d}  CA  ALA A{i:4d}    {3.8*i:8.3f}{0.:8.3f}{0.:8.3f}  1.00  0.00           C\n' for i in range(1,5))
    ref=source/(name+'_ref.pdb');ref.write_text(text)
    for i in range(3): (source/'complex'/f'{name}_frame{i}.pdb').write_text(text)
    _,xyz=ca_records(ref)
    path=tmp_path/'data/derived/fastfolding_ca'/(name+'.npy'); path.parent.mkdir(parents=True)
    np.save(path,np.stack([xyz]*3).astype(np.float32).astype(np.float16))
    old=dict(source=str(source),ref_ca_nm=xyz.tolist(),npy_sha256=digest(path))
    return name,source,path,old


def test_integrity_checks_all_indices_without_inventing_clock(tmp_path,monkeypatch):
    name,source,path,old=fixture_source(tmp_path,monkeypatch)
    row=audit(name,old)
    assert row['finite_frames']==3
    assert row['bad_adjacent_ca_distance_frames']==0
    assert row['source_index_count']==3
    assert row['verified_duration_ps'] is None
    assert row['physical_clock_status']=='UNVERIFIED_FULL_SOURCE_CLOCK'
    assert row['integrity_status']=='NO_DETECTED_FAILURE_WITH_SAMPLED_SOURCE_CORRESPONDENCE'
    (source/'complex'/f'{name}_frame1.pdb').unlink()
    row=audit(name,old)
    assert row['missing_indices']==[1]
    assert row['integrity_status']=='DATA_INTEGRITY_FAILURE'


def test_long_bond_is_not_automatically_repaired(tmp_path,monkeypatch):
    name,source,path,old=fixture_source(tmp_path,monkeypatch)
    x=np.load(path);x[1,2,0]+=4;np.save(path,x)
    row=audit(name,old)
    assert row['bad_adjacent_ca_distance_frames']==1
    assert row['recorded_hash_matches'] is False
    assert row['transformations']==[]
    assert row['integrity_status']=='DATA_INTEGRITY_FAILURE'
