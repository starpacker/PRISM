"""Bounded source discovery/identity diagnosis and registered long-window audit."""
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from prism.v2.fastfolding_clock_link import read_linked_frame
from prism.v2.fastfolding_events import geometry_observables,basin_labels,physical_dwell_frames,extract_episodes
from scripts.v5_fastfolding_subset_events import json_safe
from scripts.v5_multisource_opportunity_screen import BASE,check_budget,digest,_first_run


def verify_roles(records):
    by={r['trajectory']:r['role'] for r in records}
    if len(by)!=len(records) or by.get('1FME-1-protein')!='train_development' or by.get('CLN025-0-protein')!='coverage_evaluation':
        raise ValueError('Frozen FastFolding source roles prohibit this phase')
    return by


def recover():
    check_budget();start,cpu=time.perf_counter(),time.process_time()
    rolespath=Path('results/v5/fastfolding_events/source_roles_v1.json')
    verify_roles(json.loads(rolespath.read_text())['sources'])
    regpath=BASE/'fastfolding_spec_v1.json';registration=json.loads(regpath.read_text())
    source=Path('/liuyutian/folddata/FastFolding/1FME-1-protein');alias=Path('/liuyutian/folddata/preprocessed/preprocessedfold/BBA_325K_102ms')
    rawref=(source/'1FME-1-protein_ref.pdb').read_bytes()
    anchorspath=Path('results/v5/fastfolding_events/clock_anchors_v1.json');anchors=json.loads(anchorspath.read_text())
    samples=next(r for r in anchors['anomaly_samples'] if r['alias']=='BBA_325K_102ms')['samples'];diagnostics=[]
    for sample in samples:
        check_budget();export=sample['export_index'];stamp=sample['time_ps']
        candidates=[('old_index_offset',export-10000),('timestamp_suffix',(stamp-200)//200)]
        tests=[]
        for hypothesis,index in candidates:
            raw=source/'complex'/f'1FME-1-protein_frame{index}.pdb';side=alias/sample['filename']
            first=stamp-index*200
            row=dict(hypothesis=hypothesis,raw_index=index,assumed_first_time_ps=first,clock_provenance_verified=False)
            try:
                _,error=read_linked_frame(raw.read_bytes(),rawref,side.read_bytes(),side.name,
                    raw_index=index,index_offset=export-index,step_ps=200,first_time_ps=first,tolerance_angstrom=.005)
                row.update(identity_status='GEOMETRY_AND_TOPOLOGY_MATCH',pair_distance_error_angstrom=error,raw_sha256=digest(raw),sidecar_sha256=digest(side))
            except (OSError,ValueError,KeyError,IndexError) as exc:row.update(identity_status='REJECTED',reason=str(exc))
            tests.append(row)
        index=export-10000;normal=alias/f'protein_frame{export}_{200+index*200}ps.pkl'
        try:
            raw=source/'complex'/f'1FME-1-protein_frame{index}.pdb'
            _,err=read_linked_frame(raw.read_bytes(),rawref,normal.read_bytes(),normal.name,raw_index=index,index_offset=10000,step_ps=200,first_time_ps=200,tolerance_angstrom=.005)
            sibling=dict(status='SEPARATE_GEOMETRY_MATCH',raw_index=index,sidecar_sha256=digest(normal),pair_distance_error_angstrom=err)
        except (OSError,ValueError,KeyError,IndexError) as exc:sibling=dict(status='REJECTED_OR_MISSING',reason=str(exc))
        diagnostics.append(dict(sample=sample,identity_hypotheses=tests,normal_time_sibling=sibling))
    longpath=Path(registration['long_window_config'])
    if digest(longpath)!=registration['long_window_config_sha256']:raise ValueError('Original long protocol changed')
    config=json.loads(longpath.read_text());specpath=Path('results/v5/fastfolding_events/spec_v1.json');spec=json.loads(specpath.read_text())
    nativepath=Path('results/v5/fastfolding_events/native_inventory_v1.json');native=next(r for r in json.loads(nativepath.read_text())['trajectories'] if r['trajectory']=='CLN025-0-protein')
    rolespath=Path('results/v5/fastfolding_events/source_roles_v1.json');role=next(r for r in json.loads(rolespath.read_text())['sources'] if r['trajectory']=='CLN025-0-protein')
    if role['role']!='coverage_evaluation':raise ValueError('CLN025 evaluation role changed')
    if native['status']!='EXACT_STATIC_SEQUENCE_MATCH' or digest(native['reference'])!=native['reference_sha256']:raise ValueError('Native reference changed')
    ca_reference=np.asarray(native['reference_ca_nm']);rawsource=Path(config['raw_directory']);ref=Path(config['raw_reference_pdb']['path']).read_bytes()
    cache=np.load('data/derived/fastfolding_ca/CLN025-0-protein.npy',mmap_mode='r')
    window_frames=1+round((config['observation_ns']+config['forecast_ns'])*1000/config['step_ps'])
    origin_offset=round(config['observation_ns']*1000/config['step_ps']);dwell=physical_dwell_frames(config['step_ps'],spec)
    windows=[]
    for first in config['candidate_first_frames']:
        check_budget();records=[];failures=[]
        for i in range(first,first+window_frames):
            if i%100==0:check_budget()
            raw=rawsource/'complex'/f'CLN025-0-protein_frame{i}.pdb'
            filename=f'protein_frame{i+config["index_offset"]}_{config["first_time_ps"]+i*config["step_ps"]}ps.pkl'
            success=False
            for name in config['clock_aliases']:
                side=Path(config['clock_directory'])/name/filename
                try:
                    rawbytes=raw.read_bytes();sidebytes=side.read_bytes()
                    _,err=read_linked_frame(rawbytes,ref,sidebytes,filename,raw_index=i,index_offset=config['index_offset'],step_ps=config['step_ps'],first_time_ps=config['first_time_ps'],tolerance_angstrom=config['max_ca_pair_distance_error_angstrom'])
                    ca=np.array([[float(l[j:j+8]) for j in (30,38,46)] for l in rawbytes.decode().splitlines() if l.startswith('ATOM') and l[12:16]==' CA '])*.1
                    if not np.array_equal(ca.astype(np.float32).astype(np.float16),cache[i]):raise ValueError('Cache/raw geometry mismatch')
                    records.append(dict(index=i,time_ps=config['first_time_ps']+i*config['step_ps'],raw_sha256=digest(raw),sidecar_sha256=digest(side),pair_error_angstrom=err));success=True;break
                except (OSError,ValueError,KeyError,IndexError) as exc:last_error=str(exc)
            if not success:failures.append(dict(index=i,reason=last_error))
        row=dict(first_frame=first,last_frame=first+window_frames-1,origin_frame=first+origin_offset,role='coverage_evaluation',
                 status='VERIFIED_ORIGINAL_LONG_WINDOW' if not failures else 'FAILED_WINDOW_REVERIFICATION',frame_records=records,failures=failures)
        if not failures:
            obs=geometry_observables(np.asarray(cache[first:first+window_frames],float),ca_reference)
            labels=basin_labels(obs['q'],obs['rmsd_nm'],np.ones(window_frames,bool),spec)
            initial=labels[origin_offset-dwell+1:origin_offset+1]
            basin=int(initial[-1]) if len(initial)==dwell and initial[-1] in (0,1) and (initial==initial[-1]).all() else None
            tasks={}
            for horizon in (20,100):
                future=labels[origin_offset+1:origin_offset+1+round(horizon*1000/config['step_ps'])]
                onset=_first_run(future==1-basin,dwell) if basin is not None else None
                tasks[str(horizon)]=dict(eligible=basin is not None,direction=('unfolding' if basin==1 else 'folding') if basin is not None else None,
                                         positive=onset is not None,onset_ns=(onset+1)*config['step_ps']/1000 if onset is not None else None,
                                         right_censored=basin is not None and onset is None)
            row.update(observational_duration_ns=(window_frames-1)*config['step_ps']/1000,
                       q=obs['q'].tolist(),rmsd_nm=obs['rmsd_nm'].tolist(),labels=labels.tolist(),
                       whole_window_observational_episodes=extract_episodes(labels,dwell),registered_origin_tasks=tasks,
                       independent_sources=1,effective_sample_size=None,
                       note='Whole102ns observational episode accounting is separate from registered-origin20ns/100ns first passage; no historical counts pooled')
        windows.append(row);print('CLN025',first,row['status'],row.get('registered_origin_tasks'),flush=True)
    discoveries=dict(original_source_roots_checked={'/gpfs/share/home/2201111701/MujieLin/MDdata':Path('/gpfs/share/home/2201111701/MujieLin/MDdata').exists(),'/share/liuyutian/folddata':Path('/share/liuyutian/folddata').exists()},
                     primary_local_source_entries=sorted(p.name for p in source.iterdir()),
                     searched_code_roots=['/liuyutian/folding/FoldFlow','/liuyutian/folding/BiHiTo','/liuyutian/Aevum'],
                     search_scope='Bounded source/export scripts and known local original-MD references, not whole filesystem. No original clock-bearing MD source/export manifest located.',
                     secondary_timing_claim='FoldFlow/docs/TRAINING_NOISE_PROPOSALS.md states200ps but is not original physical-clock provenance',
                     secondary_claim_sha256=digest('/liuyutian/folding/FoldFlow/docs/TRAINING_NOISE_PROPOSALS.md'))
    result=dict(schema='goal4.1-R-fastfolding-recovery-v1',code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                inputs={str(p):digest(p) for p in (regpath,anchorspath,longpath,specpath,nativepath,rolespath,Path(__file__))},
                primary_recovery_status='RECOVERY_PARTIAL',full_source_clock_certified=False,new_continuous_primary_segments_certified=[],
                reason='Some timestamp anomalies map geometrically to different tail frames with changed numeric offset; original MD/export physical-clock provenance remains absent. Do not choose duplicates by nominal grid or extrapolate anchors.',
                provenance_discovery=discoveries,anomaly_identity_diagnostics=diagnostics,long_evaluation_windows=windows,
                original_protocol_preserved=True,CLN025_used_for_development=False,wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,
                no_full_cache_rescan=True,model_scoring=0,gpu_experiments=0,downloads=0)
    (BASE/'fastfolding_recovery_v1.json').write_text(json.dumps(json_safe(result),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':recover()
