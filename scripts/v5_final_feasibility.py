"""Final bounded mdCATH competing-regional-destabilization feasibility gate.

Reuses registered native region selection, labels, canonical groups and statistics.
No model or native geometry is read until the coverage gate passes.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import gzip
import json
import subprocess
import time
import tomllib

import h5py
import numpy as np

from prism.data import md_group,md_sequence,mdcath_pdb_records,md_residue_keys
from scripts import v2_benchmark_mdcath_t07 as t07
from scripts.v5_multisource_opportunity_screen import competing_event,sealed_sources

BASE=Path('results/v5/final_feasibility')
SPEC=BASE/'spec_v1.json'


def read(path):return json.loads(Path(path).read_text())
def digest(path):return sha256(Path(path).read_bytes()).hexdigest()
def write(path,obj):
    with Path(path).open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')
def spec():return read(SPEC)
def check_budget():
    end=datetime.strptime(spec()['deadline_utc'],'%Y-%m-%d %H:%M:%S UTC').replace(tzinfo=timezone.utc)
    if datetime.now(timezone.utc)>=end:raise TimeoutError('Absolute90-minute final-gate deadline reached')
def root():return Path(tomllib.loads(Path('configs/local.toml').read_text())['paths']['mdcath'])
def assert_replica(r):
    if r not in (0,1):raise ValueError('Reserved replica is inaccessible to this training experiment')


def allowed_components(rows,sealed,accessions):
    parent={}
    def find(a):
        parent.setdefault(a,a)
        if parent[a]!=a:parent[a]=find(parent[a])
        return parent[a]
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[b]=a
    for r in rows:union('c:'+r['cluster'],'p:'+r['system'][:4].lower())
    blocked={find('c:'+r['cluster']) for r in rows if r['split']!='train' or r['cluster'] in sealed or r['system'][:4].lower() in accessions}
    return [find('c:'+r['cluster']) not in blocked for r in rows]


def dssp_digest(codes):
    return sha256(np.asarray(codes,dtype='S1').tobytes()).hexdigest()


def select_pair(queries):
    candidates=sorted((q for q in queries if not q['heldout_query'] and len(q['residues'])>=6),key=lambda q:q['residues'][0])
    if len(candidates)<2 or candidates[-1]['residues'][0]-candidates[0]['residues'][-1]<10:return None
    return [candidates[0],candidates[-1]]


def label(a,b,origin):
    a,b=np.asarray(a,float),np.asarray(b,float)
    past=np.array([a[max(0,origin-2):origin+1],b[max(0,origin-2):origin+1]])
    prefix_ok=past.shape==(2,3) and np.isfinite(past).all()
    event=competing_event(a,b,origin,16,3,.25)
    complete=prefix_ok and event['eligible'] and event['category']!='UNRESOLVED'
    if not prefix_ok:event.update(category='UNRESOLVED',reason='invalid_or_incomplete_history')
    leads=[v for v in event['onsets'] if v is not None]
    onset=min(leads) if leads else None
    code={'REGION_A_FIRST':0,'REGION_B_FIRST':1,'SIMULTANEOUS':2}
    target=14*code[event['category']]+onset-1 if event['category'] in code else 42
    return {**event,'onset':onset,'outcome_bin':target if complete else None,'predictive_eligible':bool(complete),
            'prefix_valid':bool(prefix_ok),'historyA':past[0].tolist() if prefix_ok else None,'historyB':past[1].tolist() if prefix_ok else None}


def competing_pmf(hazard):
    h=np.asarray(hazard,float)
    if h.ndim!=3 or h.shape[1:]!=(14,4) or not np.isfinite(h).all() or (h<0).any() or not np.allclose(h.sum(-1),1):raise ValueError('Require14 normalized joint4-class hazards')
    # Fitting routine applies fixed smoothing before this probability conversion.
    survival=np.cumprod(h[:,:,0],axis=1);before=np.column_stack((np.ones(len(h)),survival[:,:-1]))
    return np.column_stack([before*h[:,:,k] for k in (1,2,3)]+[survival[:,-1]])


def risks(pmf,target):
    p=np.asarray(pmf,float);y=np.asarray(target,int)
    if p.shape!=(len(y),43) or not np.isfinite(p).all() or (p<=0).any() or not np.allclose(p.sum(1),1) or not np.all((y>=0)&(y<43)):raise ValueError('Invalid joint competing-event PMF/label')
    nll=-np.log(p[np.arange(len(y)),y]);cdf=np.cumsum(p[:,:42].reshape(-1,3,14),axis=-1)
    truth=np.zeros_like(cdf)
    for i,k in enumerate(y):
        if k<42:truth[i,k//14,k%14:]=1
    return nll,np.mean((cdf-truth)**2,axis=(1,2))


def coverage_gate(c):
    r=spec()['gate_A']
    checks=dict(clusters=c['clusters']>=r['min_clusters'],A_events=c['A_events']>=r['min_each_exclusive_events'],B_events=c['B_events']>=r['min_each_exclusive_events'],
                A_event_clusters=c['A_clusters']>=r['min_each_branch_event_clusters'],B_event_clusters=c['B_clusters']>=r['min_each_branch_event_clusters'],
                eligible_origins=c['eligible_origins']>=r['min_eligible_origins'],censoring=c['censoring_rate'] is not None and c['censoring_rate']<=r['max_censoring_fraction'])
    return dict(passed=all(checks.values()),checks=checks)


def freeze_static():
    check_budget();start=time.perf_counter();cpu=time.process_time();s=spec()
    for p,h in s['source_sha256'].items():
        if digest(p)!=h:raise ValueError(f'Preregistered source changed:{p}')
    canonical=read('data/splits/global_canonical.json')['systems'];sealed,accessions,hashes=sealed_sources()
    if hashes!=s['cohort']['sealed_roster_hashes']:raise ValueError('Sealed rosters changed after preregistration')
    allowed=allowed_components(canonical,sealed,accessions)
    permitted={r['system']:r for r,a in zip(canonical,allowed,strict=True) if a and r['dataset']=='mdCATH' and r['split']=='train'}
    cases=[]
    for record in s['cohort']['domains']:
        check_budget();name=record['system'];path=root()/record['file']
        out=dict(record,selected_pair=None,status='STATIC_FAILURE')
        try:
            if name not in permitted or any(record[k]!=permitted[name][k] for k in ('cluster','seq_hash','n_residues')):raise ValueError('Protected/transitive source or canonical identity mismatch')
            if t07._tag(path)!=record['file_stat']:raise ValueError('Source stat changed')
            with h5py.File(path,'r') as f:
                domain=md_group(f)
                if domain.name.strip('/')!=name or sha256(md_sequence(domain).encode()).hexdigest()!=record['seq_hash']:raise ValueError('Static domain/sequence mismatch')
                queries=t07._reference_regions(domain);pair=select_pair(queries)
                out.update(queries=queries,selected_pair=pair,reference_pdb_sha256=sha256(domain['pdbProteinAtoms'][()]).hexdigest(),status='STATIC_PAIR' if pair else 'NO_STATIC_PAIR')
        except (ValueError,KeyError,OSError,RuntimeError) as exc:out['failure']=str(exc)
        cases.append(out)
    result=dict(spec_sha256=digest(SPEC),cases=cases,counts=dict(Counter(c['status'] for c in cases)),sealed_hashes=hashes,
                wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,dynamic_outcomes_read=0)
    write(BASE/'static_v1.json',result);print('static',result['counts'],flush=True)


def coverage():
    check_budget();start=time.perf_counter();cpu=time.process_time();static=read(BASE/'static_v1.json')
    if static['spec_sha256']!=digest(SPEC):raise ValueError('Static registration/spec mismatch')
    outcomes=[];sources=[];series=[]
    for case in static['cases']:
        check_budget()
        if case['selected_pair'] is None:continue
        path=root()/case['file']
        if t07._tag(path)!=case['file_stat']:raise ValueError('Frozen native source changed')
        with h5py.File(path,'r') as f:
            domain=md_group(f)
            if sha256(domain['pdbProteinAtoms'][()]).hexdigest()!=case['reference_pdb_sha256'] or sha256(md_sequence(domain).encode()).hexdigest()!=case['seq_hash']:raise ValueError('Frozen native identity changed')
            keys=list(dict.fromkeys(md_residue_keys(mdcath_pdb_records(domain))))
            for q in case['selected_pair']:
                if [list(keys[i]) for i in q['residues']]!=q['pdb_residue_keys']:raise ValueError('DSSP residue mapping changed')
            for replica in spec()['cohort']['replicas']:
                assert_replica(replica);meta=dict(system=case['system'],cluster=case['cluster'],replica=replica,temperature_K=413)
                t0=time.perf_counter();c0=time.process_time()
                try:
                    trace=domain['413'][str(replica)];array=trace['dssp'];nframes=int(trace.attrs['numFrames'])
                    if trace['coords'].attrs.get('unit')!='Angstrom' or array.shape!=(nframes,case['n_residues']) or trace['coords'].shape!=(nframes,int(domain.attrs['numProteinAtoms']),3):raise ValueError('Native units/shape/source metadata mismatch')
                    codes=array[:min(85,nframes)]
                    if h5py.check_string_dtype(array.dtype) is None:raise ValueError('Non-string DSSP source')
                    valid=np.isin(codes,t07.DSSP_SYMBOLS);vals=[]
                    for q in case['selected_pair']:
                        loss=t07.regional_loss(codes,q).astype(float);loss[~valid[:,q['residues']].all(1)]=np.nan;vals.append(loss)
                    for origin in spec()['event']['origins']:
                        result=label(*vals,origin)
                        result={k:v for k,v in result.items() if k not in ('recovery','recovery_onset')}
                        outcomes.append(dict(**meta,origin=origin,region_ids=[q['query'] for q in case['selected_pair']],**result))
                    series.append(dict(**meta,region_loss=[[float(x) if np.isfinite(x) else None for x in v] for v in vals]))
                    sources.append(dict(**meta,status='MEASURED',native_frames=nframes,frames_read=len(codes),native_dssp_sha256=dssp_digest(codes),
                         sampling_ns=1,clock_support='Inherited mdCATH/T07 documented1ns sampling; local HDF5 lacks per-frame timestamps',wall_seconds=time.perf_counter()-t0,cpu_seconds=time.process_time()-c0))
                except (ValueError,KeyError,OSError,IndexError) as exc:
                    sources.append(dict(**meta,status='SOURCE_FAILURE',reason=str(exc),wall_seconds=time.perf_counter()-t0,cpu_seconds=time.process_time()-c0))
        print('coverage',case['system'],len(outcomes),flush=True)
    resolved=[r for r in outcomes if r['predictive_eligible']];counts=Counter(r['category'] for r in resolved)
    branchkeys={name:{(r['system'],r['temperature_K'],r['replica'],r['region_ids'][i],r['origin']+r['onset']) for r in resolved if r['category']==name} for i,name in enumerate(('REGION_A_FIRST','REGION_B_FIRST'))}
    groups={r['cluster'] for r in resolved};eventgroups={name:{r['cluster'] for r in resolved if r['category']==name} for name in ('REGION_A_FIRST','REGION_B_FIRST')}
    c=dict(clusters=len(groups),eligible_origins=len(resolved),A_events=len(branchkeys['REGION_A_FIRST']),B_events=len(branchkeys['REGION_B_FIRST']),
           A_clusters=len(eventgroups['REGION_A_FIRST']),B_clusters=len(eventgroups['REGION_B_FIRST']),censoring_rate=counts['CENSORED']/len(resolved) if resolved else None)
    result=dict(spec_sha256=digest(SPEC),static_sha256=digest(BASE/'static_v1.json'),cohort_domains=400,registered_source_denominator=800,registered_origin_denominator=2400,
                static_counts=static['counts'],measured_sources=sum(r['status']=='MEASURED' for r in sources),source_failures=sum(r['status']=='SOURCE_FAILURE' for r in sources),
                observed_origins=len(outcomes),static_unavailable_origins=sum(c['selected_pair'] is None for c in static['cases'])*6,
                category_counts=dict(Counter(r['category'] for r in outcomes)),exclusions=dict(Counter(r.get('reason','eligible') for r in outcomes if not r['predictive_eligible'])),
                coverage=c,gate_A=coverage_gate(c),branch_event_clusters={k:sorted(v) for k,v in eventgroups.items()},eligible_clusters=sorted(groups),
                zero_exposure_static_clusters=sorted({c['cluster'] for c in static['cases'] if c['selected_pair'] is not None}-groups),
                deduplicated_branch_event_keys={k:[list(v) for v in sorted(vals)] for k,vals in branchkeys.items()},outcomes=outcomes,sources=sources,
                independent_mother_source_count=None,independence='Replica0/1 are source roles, not independence certificates; all inference grouped by canonical sequence cluster; origins disjoint',
                wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,predictive_models_fit=0)
    with gzip.open(BASE/'region_series_v1.json.gz','xt') as f:json.dump(series,f,separators=(',',':'),allow_nan=False)
    write(BASE/'coverage_v1.json',result);print('GATE_A',json.dumps(c),result['gate_A'],flush=True)


if __name__=='__main__':
    parser=ArgumentParser();parser.add_argument('stage',choices=['static','coverage']);args=parser.parse_args()
    {'static':freeze_static,'coverage':coverage}[args.stage]()
