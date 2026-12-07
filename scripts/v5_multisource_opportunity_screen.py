"""Coverage-only multi-source opportunity screening; no model fitting/scoring."""
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np

BASE=Path('results/v5/multisource_opportunities')
STATUSES={'ELIGIBLE_FOR_GAP_TEST','ELIGIBLE_AS_PROPAGATOR_STRESS_TEST','COVERAGE_ONLY','INSUFFICIENT_EVENTS',
          'INSUFFICIENT_INDEPENDENCE','INVALID_PHYSICAL_CLOCK','LABEL_UNRESOLVED','EXPRESSIVENESS_LIMITED',
          'PREVIOUSLY_REJECTED','RESOURCE_LIMIT_REACHED','NOT_RUN'}


def check_budget():
    spec=json.loads((BASE/'spec_v1.json').read_text())
    end=datetime.strptime(spec['budget']['deadline_utc'],'%Y-%m-%d %H:%M:%S UTC').replace(tzinfo=timezone.utc)
    if datetime.now(timezone.utc)>=end:raise TimeoutError('Registered resource cap reached; checkpoint before further dynamic reads')


def step_ns(value,unit):
    factors={'fs':1e-6,'ps':1e-3,'ns':1.,'us':1000.}
    if unit not in factors or not np.isfinite(value) or value<=0:raise ValueError('Require positive finite physical interval with registered unit')
    return float(value)*factors[unit]


def dwell_samples(duration_ns,sampling_ns):
    if not np.isfinite([duration_ns,sampling_ns]).all() or sampling_ns<=0 or duration_ns<sampling_ns:
        raise ValueError('Event duration must be resolved by the sampling interval')
    return 1+int(np.ceil(duration_ns/sampling_ns))


def _first_run(mask,n):
    count=0
    for i,x in enumerate(mask):
        count=count+1 if x else 0
        if count>=n:return i-n+1
    return None


def competing_event(a,b,origin,horizon,dwell,threshold):
    """Registered two-region first destabilization; leads relative to origin.

    Recovery is measured only for the first exclusive branch; simultaneous
    observations remain a separate category. Complete future observation is
    required for risk eligibility; missing outcomes are unresolved, not zero.
    """
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.ndim!=1 or b.shape!=a.shape or origin<1 or horizon<dwell or dwell<2:
        raise ValueError('Require matching 1D series and resolved protocol')
    out=dict(eligible=False,category='UNRESOLVED',onsets=[None,None],recovery=None,recovery_onset=None)
    if origin+horizon>=len(a):return {**out,'reason':'incomplete_future'}
    prefix=np.array([a[origin-1:origin+1],b[origin-1:origin+1]])
    if not np.isfinite(prefix).all() or (prefix>=threshold).any():return {**out,'reason':'origin_not_both_intact'}
    future=np.stack([a[origin+1:origin+horizon+1],b[origin+1:origin+horizon+1]])
    if not np.isfinite(future).all():return {**out,'eligible':True,'reason':'nonfinite_future'}
    onsets=[_first_run(x>=threshold,dwell) for x in future]
    leads=[v+1 if v is not None else None for v in onsets]
    if onsets==[None,None]:category='CENSORED'
    elif onsets[0] is not None and onsets[0]==onsets[1]:category='SIMULTANEOUS'
    elif onsets[1] is None or (onsets[0] is not None and onsets[0]<onsets[1]):category='REGION_A_FIRST'
    else:category='REGION_B_FIRST'
    out.update(eligible=True,category=category,onsets=leads)
    if category in ('REGION_A_FIRST','REGION_B_FIRST'):
        k=0 if category=='REGION_A_FIRST' else 1
        start=onsets[k]+dwell
        remaining=future[k,start:]
        hit=_first_run(remaining<threshold,dwell)
        out.update(recovery='RECOVERED' if hit is not None else ('INSUFFICIENT_FOLLOWUP' if len(remaining)<dwell else 'NO_RECOVERY_BY_HORIZON'),
                   recovery_onset=start+hit+1 if hit is not None else None)
    return out


def clock_segments(records,step):
    """No nominal-grid tie breaking: ambiguity or absent identity splits exposure."""
    if not np.isfinite(step) or step<=0:raise ValueError('Positive clock step required')
    segments=[];current=[];previous=None
    for r in sorted(records,key=lambda x:x['index']):
        times=r['times']
        good=r.get('identity_verified') is True and len(times)==1 and np.isfinite(times[0])
        if not good:
            if current:segments.append(current)
            current=[];previous=None;continue
        if previous is not None and (r['index']!=previous['index']+1 or not np.isclose(times[0]-previous['times'][0],step,rtol=0,atol=1e-9)):
            if current:segments.append(current)
            current=[]
        current.append(r['index']);previous=r
    if current:segments.append(current)
    return segments


def source_allowed(row,sealed_clusters,sealed_accessions):
    return row['split'] in ('train','validation') and row['cluster'] not in sealed_clusters and row['system'][:4].lower() not in sealed_accessions


def prioritize(entries):
    """Rank frozen non-predictive coverage features only, with stable ID tie break."""
    forbidden={'scores','model_performance','brier','crps','accuracy','model_gain','confirmation_outcome'}
    for r in entries:
        if r['status'] not in STATUSES or forbidden.intersection(r):raise ValueError('Unsupported admission status or predictive-ranking input')
    eligible=[r for r in entries if r['status'] in ('ELIGIBLE_FOR_GAP_TEST','ELIGIBLE_AS_PROPAGATOR_STRESS_TEST')]
    return sorted(eligible,key=lambda r:(tuple(-float(x) for x in r['rank_features']),r['id']))[:3]


def digest(path):
    from hashlib import sha256
    return sha256(Path(path).read_bytes()).hexdigest()


def sealed_sources():
    """Read static rosters only; never touch sealed trajectory/outcome fields."""
    import subprocess
    from hashlib import sha256
    atlas_path=Path('results/benchmark/atlas_confirmation_roster_v1/config.json')
    atlas=json.loads(atlas_path.read_text())
    raw=subprocess.check_output(['git','show','98629f0b0cbcfc091b55a94e60ff0479b8df16dd:data/splits/relational_confirmation.json'])
    relational=json.loads(raw)
    clusters={k for c in atlas['cases'] for k in c['component_clusters']}
    accessions={k.lower() for c in atlas['cases'] for k in c['component_accessions']}
    clusters.update(r['cluster'] for r in relational['test'])
    accessions.update(r['system'][:4].lower() for r in relational['test'])
    return clusters,accessions,{str(atlas_path):digest(atlas_path),'git:relational_confirmation':sha256(raw).hexdigest()}


def screen_mdcath():
    from collections import Counter
    from hashlib import sha256
    import subprocess
    import time
    import tomllib
    import h5py
    from prism.data import md_group,md_residue_keys,mdcath_pdb_records,md_sequence
    check_budget();start,cpu=time.perf_counter(),time.process_time()
    spec=json.loads((BASE/'spec_v1.json').read_text());protocol=spec['new_competing_protocol']
    pairpath=BASE/'mdcath_static_pairs_v1.json';static=json.loads(pairpath.read_text())
    parent=Path(static['input_path'])
    if digest(parent)!=static['input_sha256']:raise ValueError('Frozen query source changed')
    canonicalpath=Path('data/splits/global_canonical.json');canonical=json.loads(canonicalpath.read_text())['systems']
    canon={r['system']:r for r in canonical if r['dataset']=='mdCATH'}
    clusters,accessions,sealed_hashes=sealed_sources()
    root=Path(tomllib.loads(Path('configs/local.toml').read_text())['paths']['mdcath'])
    guards=[]
    for d in static['domains']:
        row=canon[d['system']]
        allowed=source_allowed(row,clusters,accessions) and row['cluster']==d['cluster']
        guards.append(dict(system=d['system'],cluster=d['cluster'],allowed=allowed,canonical_split=row['split']))
    allowed={r['system'] for r in guards if r['allowed']}
    results=[];raw_series=[]
    for d in static['domains']:
        check_budget()
        if d['system'] not in allowed:
            results.append(dict(system=d['system'],cluster=d['cluster'],status='SEALED_OR_ROLE_MISMATCH_EXCLUDED'));continue
        if d['selected_pair'] is None:
            results.append(dict(system=d['system'],cluster=d['cluster'],status=d['static_status']));continue
        path=root/d['file']
        try:
            st=path.stat()
            if {k:getattr(st,'st_'+k) for k in ('size','mtime_ns')}!=d['file_stat']:raise ValueError('Frozen native file stat changed')
            with h5py.File(path,'r') as handle:
                g=md_group(handle);records=mdcath_pdb_records(g)
                if sha256(md_sequence(g).encode()).hexdigest()!=canon[d['system']]['seq_hash']:raise ValueError('Native topology sequence changed')
                keys=list(dict.fromkeys(md_residue_keys(records)))
                for q in d['selected_pair']:
                    if [list(keys[i]) for i in q['residues']]!=q['pdb_residue_keys']:raise ValueError('Region/reference residue correspondence changed')
                reference_sha=sha256(g['pdbProteinAtoms'][()]).hexdigest()
                for temp in protocol['temperature_K']:
                    check_budget()
                    replica=g[str(temp)]['3']
                    if replica['coords'].attrs.get('unit')!='Angstrom':raise ValueError('Unregistered native coordinate unit')
                    n=min(101,replica['dssp'].shape[0]);dssp=replica['dssp'][:n]
                    if dssp.shape[1]!=len(keys):raise ValueError('Native DSSP/topology correspondence mismatch')
                    values=[]
                    for q in d['selected_pair']:
                        native=dssp[:,q['residues']]
                        regular=[b'H',b'G',b'I'] if q['code']=='H' else [b'E',b'B']
                        loss=np.mean(~np.isin(native,regular),axis=1)
                        valid=np.isin(native,[b'H',b'G',b'I',b'E',b'B',b'T',b'S',b'C',b' ',b'']).all(axis=1)
                        loss[~valid]=np.nan;values.append(loss)
                    source=dict(system=d['system'],cluster=d['cluster'],temperature_K=temp,replica=3,
                                reference_sha256=reference_sha,native_dssp_sha256=sha256(dssp.tobytes()).hexdigest(),
                                clock_certificate='Inherited frozen T07 sampling1ns protocol; no per-frame HDF5 timestamp field',
                                sampling_ns=step_ns(1,'ns'),frames=n,selected_region_ids=[q['query'] for q in d['selected_pair']],
                                status='MEASURED_NATIVE_DSSP')
                    raw_series.append({**source,'region_loss':[[float(v) if np.isfinite(v) else None for v in a] for a in values]})
                    outcomes=[]
                    for origin in protocol['origins_ns']:
                        event=competing_event(*values,origin,protocol['horizon_ns'],dwell_samples(protocol['dwell_ns'],1),protocol['destabilized_loss_fraction_min'])
                        outcomes.append(dict(origin_ns=origin,**event))
                    results.append({**source,'outcomes':outcomes})
        except (OSError,ValueError,KeyError,IndexError) as exc:
            results.append(dict(system=d['system'],cluster=d['cluster'],status='SOURCE_OR_LABEL_FAILURE',reason=str(exc)))
    summary={}
    for temp in protocol['temperature_K']:
        rows=[r for r in results if r.get('temperature_K')==temp]
        observations=[(r,o) for r in rows for o in r['outcomes']]
        eligible=[(r,o) for r,o in observations if o['eligible']]
        categories=Counter(o['category'] for _,o in eligible)
        branch_clusters={k:sorted({r['cluster'] for r,o in eligible if o['category']==k}) for k in ('REGION_A_FIRST','REGION_B_FIRST','SIMULTANEOUS')}
        positive_clusters={r['cluster'] for r,o in eligible if o['category'] in ('REGION_A_FIRST','REGION_B_FIRST','SIMULTANEOUS')}
        sources={(r['system'],r['temperature_K'],r['replica']) for r in rows}
        distinct=set()
        for r,o in eligible:
            for k,lead in enumerate(o['onsets']):
                if lead is not None:distinct.add((r['system'],r['replica'],r['selected_region_ids'][k],o['origin_ns']+lead))
        summary[str(temp)]=dict(registered_domain_denominator=128,static_pair_domains=static['static_pair_count'],
            measured_sources=len(sources),eligible_origins=len(eligible),origin_outcomes=len(observations),
            branch_counts=dict(categories),branch_positive_clusters=branch_clusters,
            event_bearing_clusters=sorted(positive_clusters),non_event_bearing_clusters=sorted({r['cluster'] for r in rows}-positive_clusters),
            distinct_region_onsets=len(distinct),censoring_rate=categories['CENSORED']/len(eligible) if eligible else None,
            unresolved_origins=categories['UNRESOLVED'],recovery_counts=dict(Counter(o['recovery'] for _,o in eligible if o['recovery'])),
            independent_mother_sources=None,effective_sample_size=None,
            independence='One registered replica3 source per protein/temperature; no pooled temperatures, no independent-replica certification. Origins2/36/68 with16ns future are disjoint.')
    out=dict(schema='goal4.1-R-mdcath-coverage-v1',code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             inputs={**{str(p):digest(p) for p in (BASE/'spec_v1.json',pairpath,parent,canonicalpath,Path(__file__))},**sealed_hashes},
             source_guards=guards,records=results,by_temperature=summary,raw_series_artifact=str(BASE/'mdcath_region_series_v1.json'),
             wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,
             models_fit_or_scored=0,gpu_experiments=0,downloads=0)
    (BASE/'mdcath_region_series_v1.json').write_text(json.dumps(raw_series,indent=1,allow_nan=False)+'\n')
    (BASE/'mdcath_coverage_v1.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:{v:row[v] for v in ('measured_sources','eligible_origins','branch_counts','censoring_rate')} for k,row in summary.items()},indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('phase',choices=['mdcath'])
    args=parser.parse_args()
    if args.phase=='mdcath':screen_mdcath()
