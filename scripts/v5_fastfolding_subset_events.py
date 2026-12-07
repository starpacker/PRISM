"""Reverify and score every pre-registered short clock window; no full-source claims."""
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from prism.v2.fastfolding_clock_link import read_linked_frame
from prism.v2.fastfolding_events import geometry_observables,basin_labels,physical_dwell_frames,extract_episodes,regional_pathway,target_bin
from scripts.v5_fastfolding_event_inventory import digest


def json_safe(value):
    if isinstance(value, dict): return {k:json_safe(v) for k,v in value.items()}
    if isinstance(value, list): return [json_safe(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def main():
    start,cpu=time.perf_counter(),time.process_time();base=Path('results/v5/fastfolding_events')
    specpath=base/'spec_v1.json';spec=json.loads(specpath.read_text());subsetpath=base/'subset_spec_v1.json'
    subset=json.loads(subsetpath.read_text());screenpath=base/'static_screen_v1.json';screen=json.loads(screenpath.read_text())
    if not screen['complete'] or any(r['sealed_members'] for r in screen['trajectories']):raise ValueError('Static screen failed')
    configs={p:json.loads(Path(p).read_text()) for p in subset['inputs']}
    if any(digest(Path(p))!=h for p,h in subset['inputs'].items()):raise ValueError('Frozen subset inputs changed')
    nativepath=base/'native_inventory_v1.json';natives={r['trajectory']:r for r in json.loads(nativepath.read_text())['trajectories']}
    jobs=[]
    for p,c in configs.items():
        if 'cln025' in p:
            jobs.append(('CLN025-0-protein',c,c))
        else:
            for r in c['runs']:
                if r['run_directory_name']=='1FME-1-protein':jobs.append((r['run_directory_name'],c,r))
    windows=[]
    for name,c,run in jobs:
        native=natives[name]
        if native['status']!='EXACT_STATIC_SEQUENCE_MATCH':raise ValueError('Unresolved native mapping')
        if digest(Path(native['reference']))!=native['reference_sha256']:raise ValueError('Native reference changed')
        reference=np.asarray(native['reference_ca_nm']);source=Path(run['raw_directory'])
        rawref=source/(name+'_ref.pdb');refbytes=rawref.read_bytes();cachepath=Path('data/derived/fastfolding_ca')/(name+'.npy')
        cache=np.load(cachepath,mmap_mode='r');intervals=[]
        for first in sorted(run['candidate_first_frames']):
            stop=first+91
            if intervals and first<=intervals[-1][1]:intervals[-1][1]=max(stop,intervals[-1][1])
            else:intervals.append([first,stop])
        for first,stop in intervals:
            records=[];failures=[]
            for i in range(first,stop):
                raw=source/'complex'/f'{name}_frame{i}.pdb'
                filename=f'protein_frame{i+c["index_offset"]}_{c["first_time_ps"]+i*c["step_ps"]}ps.pkl'
                linked=False
                for alias in run['clock_aliases']:
                    side=Path(c['clock_directory'])/alias/filename
                    try:
                        rawbytes=raw.read_bytes();sidebytes=side.read_bytes()
                        xyz,error=read_linked_frame(rawbytes,refbytes,sidebytes,filename,raw_index=i,
                            index_offset=c['index_offset'],step_ps=c['step_ps'],first_time_ps=c['first_time_ps'],
                            tolerance_angstrom=c['max_ca_pair_distance_error_angstrom'])
                        ca=np.array([[float(line[j:j+8]) for j in (30,38,46)] for line in rawbytes.decode().splitlines() if line.startswith('ATOM') and line[12:16]==' CA '])*.1
                        if not np.array_equal(ca.astype(np.float32).astype(np.float16),cache[i]):raise ValueError('Raw/cache mismatch')
                        records.append(dict(index=i,time_ps=c['first_time_ps']+i*c['step_ps'],raw_sha256=digest(raw),
                                            sidecar=str(side),sidecar_sha256=digest(side),pair_error_angstrom=error))
                        linked=True;break
                    except (OSError,ValueError,KeyError,IndexError,TypeError) as exc:last_error=str(exc)
                if not linked:failures.append(dict(index=i,reason=last_error))
            row=dict(trajectory=name,first_frame=first,last_frame=stop-1,frame_records=records,failures=failures,
                     status='FAILED_CLOCK_REVERIFICATION' if failures else 'VERIFIED_CLOCK_SUBSET')
            if not failures:
                obs=geometry_observables(np.asarray(cache[first:stop],float),reference)
                labels=basin_labels(obs['q'],obs['rmsd_nm'],np.ones(stop-first,bool),spec)
                dwell=physical_dwell_frames(c['step_ps'],spec);episodes=extract_episodes(labels,dwell)
                pathways=[]
                for observation in episodes['observations']:
                    if observation['source']!=0:continue
                    lo,hi=observation['origin_confirmed'],observation['end']
                    pathway=regional_pathway(obs['regional_q'][lo:hi],labels[lo:hi]==-1,dwell,spec['regional_formation']['q_min'])
                    pathway.update(initial_target_bin=list(target_bin(obs['q'][lo],obs['rmsd_nm'][lo],spec['comparable_initial_targets']['q_bin_width'],spec['comparable_initial_targets']['rmsd_nm_bin_width'])),observation_start=lo,observation_end=hi,censoring=observation['censoring'])
                    pathways.append(pathway)
                dwell_runs=[];lo=0
                for j in range(1,len(labels)+1):
                    if j==len(labels) or labels[j]!=labels[lo]:
                        dwell_runs.append(dict(label=int(labels[lo]),frames=j-lo,duration_ps=(j-lo-1)*c['step_ps'],
                                               boundary_censored=lo==0 or j==len(labels)));lo=j
                row.update(duration_ps=(stop-first-1)*c['step_ps'],dwell_frames=dwell,
                           observables={k:v.tolist() for k,v in obs.items()},labels=labels.tolist(),episodes=episodes,
                           folded_to_unfolded=sum(e['source']==1 for e in episodes['episodes']),
                           unfolded_to_folded=sum(e['source']==0 for e in episodes['episodes']),
                           intermediate_occupancy=float(np.mean(labels==-1)),dwell_runs=dwell_runs,pathways=pathways,
                           transition_path_times_ps=[e['path_frames']*c['step_ps'] for e in episodes['episodes']],
                           effective_sample_size=None,independent_transition_episodes=None,
                           independence_reason='Nonoverlapping short observations from one mother source per protein; lineage/episode independence not certified')
            windows.append(row);print(name,first,row['status'],row.get('folded_to_unfolded'),row.get('unfolded_to_folded'),flush=True)
    result=dict(scope='PREVIOUSLY_FROZEN_SHORT_WINDOW_SUBSET_ONLY',code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                inputs={str(p):digest(Path(p)) for p in [specpath,subsetpath,screenpath,nativepath,Path(__file__),*configs]},
                windows=windows,wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,
                training_cost=0,gpu_hours=0,downloaded_bytes=0,full_source_event_counts=None,
                limitations='Local static experimental-reference candidate provenance remains locally documented; no external accession audit. Subset occupancy/counts do not estimate full-source populations/rates. No predictive model or confirmation outcome used.')
    (base/'subset_events_v1.json').write_text(json.dumps(json_safe(result),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
