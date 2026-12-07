"""Read-only full-cache geometry and source-index audit; no event selection."""
import json
import os
from pathlib import Path
import re
import subprocess
import time

import numpy as np

from scripts.v5_fastfolding_event_inventory import digest


def ca_records(path):
    records = [line for line in path.read_text().splitlines() if line.startswith('ATOM') and line[12:16]==' CA ']
    return ([line[17:27] for line in records],
            np.array([[float(line[j:j+8]) for j in (30,38,46)] for line in records])*.1)


def audit(name, old):
    start = time.perf_counter()
    path=Path('data/derived/fastfolding_ca')/(name+'.npy')
    x=np.load(path,mmap_mode='r')
    source=Path(old['source']); refpath=source/(name+'_ref.pdb')
    refkeys,ref=ca_records(refpath)
    finite_frames=0; bad_bond_frames=0; min_bond=float('inf'); max_bond=0.
    max_raw_step=0.; max_centered_step=0.; max_com_step=0.
    previous=None
    for lo in range(0,len(x),8192):
        a=np.asarray(x[lo:lo+8192],dtype=np.float32)
        valid=np.isfinite(a).all(axis=(1,2)); finite_frames+=int(valid.sum())
        bond=np.linalg.norm(np.diff(a,axis=1),axis=-1)
        bad_bond_frames+=int(((bond<.25)|(bond>.5)|~np.isfinite(bond)).any(axis=1).sum())
        if np.isfinite(bond).any():
            min_bond=min(min_bond,float(np.nanmin(bond)))
            max_bond=max(max_bond,float(np.nanmax(bond)))
        joined=a if previous is None else np.concatenate([previous[None],a])
        if len(joined)>1:
            com=joined.mean(axis=1)
            centered=joined-com[:,None]
            max_raw_step=max(max_raw_step,float(np.nanmax(np.linalg.norm(np.diff(joined,axis=0),axis=-1))))
            max_centered_step=max(max_centered_step,float(np.nanmax(np.linalg.norm(np.diff(centered,axis=0),axis=-1))))
            max_com_step=max(max_com_step,float(np.nanmax(np.linalg.norm(np.diff(com,axis=0),axis=-1))))
        previous=a[-1].copy()
    # Inspect every source filename without reading all raw atom coordinates.
    seen=set(); duplicate=0; unexpected=0
    pattern=re.compile(re.escape(name)+r'_frame(\d+)\.pdb')
    with os.scandir(source/'complex') as entries:
        for e in entries:
            m=pattern.fullmatch(e.name)
            if not m:
                unexpected+=1; continue
            i=int(m[1]); duplicate+=int(i in seen); seen.add(i)
    missing=sorted(set(range(len(x)))-seen)
    extra=sorted(seen-set(range(len(x))))
    samples=[]
    for i in sorted(set(np.linspace(0,len(x)-1,5,dtype=int).tolist())):
        raw=source/'complex'/f'{name}_frame{i}.pdb'
        if not raw.exists():
            samples.append(dict(index=i,status='MISSING')); continue
        keys,xyz=ca_records(raw)
        quantized=xyz.astype(np.float32).astype(np.float16)
        samples.append(dict(index=i,pdb_sha256=digest(raw),topology_matches=keys==refkeys,
                            cache_matches_quantized_source=bool(np.array_equal(x[i],quantized)),
                            max_cache_error_nm=float(np.max(np.abs(np.asarray(x[i],float)-xyz))) if xyz.shape==x[i].shape else None))
    matched=all(r.get('topology_matches') and r.get('cache_matches_quantized_source') for r in samples)
    status='NO_DETECTED_FAILURE_WITH_SAMPLED_SOURCE_CORRESPONDENCE'
    if missing or extra or duplicate or finite_frames!=len(x) or not matched:
        status='DATA_INTEGRITY_FAILURE'
    elif bad_bond_frames:
        status='COORDINATE_ARTIFACT_OR_GEOMETRY_FAILURE_UNRESOLVED'
    return dict(trajectory=name,cache_sha256=digest(path),recorded_hash_matches=digest(path)==old['npy_sha256'],
                shape=list(x.shape),dtype=str(x.dtype),reference_sha256=digest(refpath),reference_residue_keys=refkeys,
                reference_matches_provenance=bool(np.allclose(ref,old['ref_ca_nm'],atol=.000051)),
                finite_frames=finite_frames,bad_adjacent_ca_distance_frames=bad_bond_frames,
                adjacent_ca_distance_nm_range=[min_bond,max_bond],
                max_raw_step_nm=max_raw_step,max_centered_step_nm=max_centered_step,max_com_step_nm=max_com_step,
                source_index_count=len(seen),missing_indices=missing,extra_indices=extra,duplicate_numeric_indices=duplicate,
                unexpected_directory_entries=unexpected,source_samples=samples,integrity_status=status,
                physical_clock_status='UNVERIFIED_FULL_SOURCE_CLOCK',verified_duration_ps=None,
                clock_reason='Frame counts and nominal cache-script 200 ps claim do not verify full-source timing',
                boundary_status='UNRESOLVED_NO_BOX_METADATA_IN_CACHE',transformations=[],
                limitations='All cached frames checked geometrically; raw-source topology and coordinate correspondence sampled at five fixed indices. Centering removes translation only; centered steps retain rotation and conformation.',
                wall_seconds=time.perf_counter()-start)


def main():
    start,cpu=time.perf_counter(),time.process_time()
    screen=Path('results/v5/fastfolding_events/static_screen_v1.json')
    roles=Path('results/v5/fastfolding_events/source_roles_v1.json')
    frozen=json.loads(screen.read_text())
    if not frozen['complete'] or any(r['sealed_members'] for r in frozen['trajectories']):
        raise ValueError('Incomplete or sealed static screen')
    if json.loads(roles.read_text())['screen_sha256']!=digest(screen):
        raise ValueError('Source-role screen changed')
    provenance=Path('results/v5/fastfolding_audit_v1.json')
    result=dict(stage='INTEGRITY_NOT_EVENT_COVERAGE',code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                inputs={str(p):digest(p) for p in (screen,roles,provenance,Path(__file__))},trajectories=[],
                seed=None,gpu_hours=0,downloaded_bytes=0,training_cost=0)
    dest=Path('results/v5/fastfolding_events/integrity_v1.json')
    for name,old in sorted(json.loads(provenance.read_text()).items()):
        row=audit(name,old);result['trajectories'].append(row)
        result.update(wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu)
        dest.write_text(json.dumps(result,indent=2)+'\n')
        print(name,row['integrity_status'],row['bad_adjacent_ca_distance_frames'],round(row['wall_seconds'],2),flush=True)


if __name__=='__main__': main()
