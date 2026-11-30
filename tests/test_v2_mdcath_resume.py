import json

import pytest

from prism.v2 import coverage, inventory, registry
from scripts import v2_mdcath_parallel as scan


def test_resume_verifies_path_and_source_fingerprint(tmp_path):
    path = tmp_path / 'mdcath_dataset_abc.h5'
    path.write_bytes(b'metadata fixture')
    path = str(path)
    row = dict(dataset='mdCATH',system='abc',note='~1 ns',temperatures_k=[320],n_atoms=2,
               files=[dict(path=f'{path}:abc/320/0',n_frames=44,dt_ps=1)])
    current = {'abc':path}
    assert scan.restore({'mdcath':[row]},tmp_path,current) == {}
    assert scan.restore({'mdcath':[row]},tmp_path,current,allow_legacy=True)[path]['files'][0]['dt_ps'] == 1000
    fingerprints = [scan.source(path)]
    (tmp_path/scan.bundle_name(fingerprints)).write_text(json.dumps(
        dict(schema=scan.SCHEMA,inputs=fingerprints,rows=[row])))
    assert set(scan.restore({},tmp_path,current)) == {path}
    with open(path,'ab') as f:
        f.write(b' changed')
    assert scan.restore({},tmp_path,current) == {}


def test_mdcath_metadata_counts_frame_intervals(tmp_path):
    h5py = pytest.importorskip('h5py')
    path = tmp_path/'mdcath_dataset_abc.h5'
    with h5py.File(path,'w') as f:
        f['abc/element'] = [b'C', b'H']
        f.create_dataset('abc/320/0/coords',shape=(2,2,3),dtype='f4')
        f.create_dataset('abc/320/1/coords',shape=(101,2,3),dtype='f4')
    system = inventory._h5_metadata(path)
    assert system.error is None
    assert [f.dt_ps for f in system.files] == [1000,1000]
    spans = [(f.n_frames - 1) * f.dt_ps / 1000 for f in system.files]
    assert spans == [1,100]
    facts = coverage.facts_from_inventory({}, dict(n_ok=1,duration_ns_per_replica=spans,
        duration_replica_counts={'1':1,'100':1},n_replicas=2))
    row = coverage.evaluate_task(next(t for t in registry.TASKS if t.id=='T15'),facts)
    assert '1/2 replicas span >= 100 ns (before history)' in row['data_support']
    assert row['coverage_status'] == 'ready'
