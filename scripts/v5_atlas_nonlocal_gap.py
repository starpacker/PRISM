"""Registered ATLAS prefix-only information-gap feasibility experiment.

All formal comparisons use training-cluster out-of-fold predictions. This is
neither a rollout, a task admission test, nor an intervention experiment.
"""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
import subprocess
import time
import tomllib

import mdtraj as md
import numpy as np

from prism.v2 import atlas, operators as ops
from prism.v3.task_admission import Contract, cluster_interval
from scripts import v2_benchmark_atlas_rotamer as rot
from scripts import v2_benchmark_atlas_shared_kernel as kernel
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v5_multisource_opportunity_screen import sealed_sources

BASE=Path(os.environ.get('PRISM_ATLAS_GAP_OUTPUT','results/v5/atlas_nonlocal_gap'))
SPEC=BASE/'spec_v1.json'
ARMS=('A','B','C','D','E')


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    path=Path(path)
    with path.open('x') as out:
        json.dump(data,out,indent=2,allow_nan=False);out.write('\n')


def read(path):
    return json.loads(Path(path).read_text())


def spec():
    return read(SPEC)


def check_budget():
    deadline=datetime.strptime(spec()['deadline_utc'],'%Y-%m-%d %H:%M:%S UTC').replace(tzinfo=timezone.utc)
    if datetime.now(timezone.utc)>=deadline:raise TimeoutError('Registered90-minute execution cap reached')


def assert_train(row,sealed,accessions):
    if (row['split']!='train' or row['cluster'] in sealed or row['system'][:4].lower() in accessions
            or row.get('replica')!=1 or row.get('track')!='train'):
        raise ValueError('Only unsealed canonical-training R1 sources authorized')


def hazard_pmf(hazard):
    h=np.asarray(hazard,float)
    if h.ndim!=2 or h.shape[1]!=49 or not np.isfinite(h).all():raise ValueError('Require49 finite hazards')
    h=np.clip(h,1e-6,1-1e-6)
    survival=np.cumprod(1-h,axis=1)
    return np.column_stack((h*np.column_stack((np.ones(len(h)),survival[:,:-1])),survival[:,-1]))


def risks(pmf,onsets):
    p=np.asarray(pmf,float);t=np.asarray(onsets,int)
    if p.shape!=(len(t),50) or (p<=0).any() or not np.allclose(p.sum(axis=1),1) or not np.all((t>=1)&(t<=50)):
        raise ValueError('Require a proper50-bin event/survivor distribution')
    nll=-np.log(p[np.arange(len(t)),t-1])
    truth=np.arange(1,50)[None,:]>=t[:,None]
    return nll,np.mean((np.cumsum(p[:,:49],axis=1)-truth)**2,axis=1)


def hazard_rows(x,onsets,clusters):
    x=np.asarray(x,float);onsets=np.asarray(onsets,int);clusters=np.asarray(clusters)
    lead=np.arange(1,50);mask=lead[None,:]<=np.minimum(onsets,49)[:,None]
    owners,t=np.nonzero(mask)
    sizes=Counter(clusters)
    weights=np.array([1/sizes[c] for c in clusters])[owners]
    weights/=weights.mean()
    u=(t+1)/49
    design=np.column_stack((x[owners],u,u*u))
    y=((t+1)==onsets[owners]).astype(int)
    return design,y,weights,owners


def state_bytes(arm):
    return dict(A=336,B=224,C=336,D=336,E=1344)[arm]


def layout_features(theta,aux,arm,available=None):
    theta=np.asarray(theta,float)
    if theta.shape!=(21,) or not np.isfinite(theta).all():raise ValueError('Exactly21 legal target observations required')
    if arm not in ARMS:raise ValueError('Unknown layout')
    h=theta if arm in ('A','E') else theta[-14:]
    raw=np.r_[np.sin(h),np.cos(h)]
    target=rot.features(h[None])[0]
    if arm=='E':
        aux=np.asarray(aux,float)
        if aux.shape!=(6,21):raise ValueError('Probe requires6 bounded21-frame distance channels')
        available=np.ones(6) if available is None else np.asarray(available,float)
        summaries=np.array([[a[-1],a.mean(),a.std(),a[-1]-a[0]] for a in aux]).ravel()
        return np.r_[raw,aux.ravel(),target,summaries,available]
    summaries=np.zeros(4)
    if arm in ('C','D'):
        a=np.asarray(aux,float)
        if a.shape!=(21,) or not np.isfinite(a).all():raise ValueError('Require legal21-sample auxiliary prefix')
        a=a[-14:];raw=np.r_[raw,a]
        summaries=np.array([a[-1],a.mean(),a.std(),a[-1]-a[0]])
    return np.r_[np.pad(raw,(0,42-len(raw))),target,summaries]


def group_folds(clusters,n,seed):
    c=np.asarray(clusters);groups=np.unique(c)
    if len(groups)<n:raise ValueError('Insufficient independent groups for cross-fitting')
    groups=np.random.default_rng(seed).permutation(groups)
    index={g:i%n for i,g in enumerate(groups)}
    return np.array([index[g] for g in c])


def valid_match(a,b,ca):
    rule=spec()['regions']['wrong_match']
    if set(a['residues'])&set(b['residues']) or len(a['residues'])!=len(b['residues']):return False
    if abs(a['distance_nm']-b['distance_nm'])>rule['max_radial_distance_difference_nm']:return False
    ratio=max(a['seq_sep'],b['seq_sep'])/min(a['seq_sep'],b['seq_sep'])
    if ratio>rule['max_sequence_separation_ratio']:return False
    if np.linalg.norm(np.array(a['centroid'])-b['centroid'])<rule['min_centroid_separation_nm']:return False
    if min(abs(i-j) for i in a['residues'] for j in b['residues'])<rule['min_any_residue_sequence_separation']:return False
    return min(np.linalg.norm(ca[i]-ca[j]) for i in a['residues'] for j in b['residues'])>=rule['min_interregion_CA_distance_nm']


def scientific_decision(full_coverage,matched_coverage,gap,gain,region):
    if not full_coverage:return 'INSUFFICIENT_COVERAGE_OR_CONTROLS'
    if not gap['passed']:return 'NO_DEMONSTRATED_INFORMATION_GAP'
    if not matched_coverage:return 'INSUFFICIENT_COVERAGE_OR_CONTROLS'
    if not gain['passed']:return 'GAP_PRESENT_BUT_COORDINATES_INSUFFICIENT'
    if not region['passed']:return 'GAIN_NOT_REGION_SPECIFIC'
    return 'REPRESENTATION_CANDIDATE_FOUND'


def region_node(target,members):
    return dict(op='distance',a=dict(op='center',select=dict(residues=[target],names=['CA'])),
                b=dict(op='center',select=dict(residues=list(members),names=['CA'])))


def static_contact_count(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    return int(np.count_nonzero(np.linalg.norm(a[:,None,:]-b[None,:,:],axis=-1)<=.45))


def static_regions(ref,q):
    """Select physical coordinates using only static topology/reference positions."""
    atoms=list(ref.top.atoms);r=q['residue'];target=ref.top.residue(r)
    ca_atoms={a.residue.index:a for a in atoms if a.name=='CA' and a.residue.chain.index==target.chain.index}
    if r not in ca_atoms:return dict(regions=[],candidate=None,wrong=None,random=None,reason='missing_target_CA')
    ca={i:ref.xyz[0,a.index].astype(float) for i,a in ca_atoms.items()}
    eligible=sorted(i for i in ca if abs(i-r)>=12 and np.linalg.norm(ca[i]-ca[r])<=.8)
    unseen=set(eligible);components=[]
    while unseen:
        first=min(unseen);unseen.remove(first);stack=[first];part=[]
        while stack:
            i=stack.pop();part.append(i)
            nxt=sorted(j for j in unseen if abs(i-j)<=3 and np.linalg.norm(ca[i]-ca[j])<=.65)
            unseen.difference_update(nxt);stack.extend(nxt)
        components.append(sorted(part))
    side=[a.index for a in target.atoms if a.element is not None and a.element.symbol!='H' and a.name not in ('N','CA','C','O','OXT')]
    regions=[]
    for members in components:
        heavy=[a.index for a in atoms if a.residue.index in members and a.element is not None and a.element.symbol!='H']
        contacts=static_contact_count(ref.xyz[0,side],ref.xyz[0,heavy]) if side and heavy else 0
        centroid=np.mean([ca[i] for i in members],axis=0)
        regions.append(dict(residues=members,centroid=centroid.tolist(),distance_nm=float(np.linalg.norm(centroid-ca[r])),
                            seq_sep=min(abs(i-r) for i in members),contact_count=contacts,
                            atom_indices=[ca_atoms[i].index for i in members],node=region_node(r,members)))
    regions.sort(key=lambda a:(-a['contact_count'],a['distance_nm'],a['residues']))
    if not regions:return dict(regions=[],candidate=None,wrong=None,random=None,reason='no_static_nonlocal_region')
    candidate=regions[0];matches=[a for a in regions[1:] if valid_match(candidate,a,ca)]
    matches.sort(key=lambda a:(abs(a['distance_nm']-candidate['distance_nm']),abs(np.log(a['seq_sep']/candidate['seq_sep'])),a['residues']))
    alternatives=matches[1:]
    key=int.from_bytes(sha256(f"{spec()['seed']}:{q['id']}:{ref.xyz.tobytes().hex()[:64]}".encode()).digest()[:4],'little')
    random=alternatives[int(np.random.default_rng(key).integers(len(alternatives)))] if alternatives else None
    local=[]
    for delta in (-2,2):
        j=r+delta
        local.append(region_node(r,[j]) if j in ca_atoms else None)
    probe=[a['node'] for a in regions[:4]]+[None]*max(0,4-len(regions))+local
    return dict(regions=regions,candidate=candidate,wrong=matches[0] if matches else None,random=random,
                valid_match_count=len(matches),probe_nodes=probe,target_ca_index=ca_atoms[r].index,
                reason=None if matches else 'no_physically_distinct_geometry_size_matched_control')


def freeze_static():
    check_budget();start=time.perf_counter();s=spec()
    for p,h in s['sources'].items():
        if digest(p)!=h:raise ValueError(f'Changed preregistered source:{p}')
    root=Path(tomllib.loads(Path('configs/local.toml').read_text())['paths']['atlas'])
    original=[c for c in read('results/benchmark/atlas_t03_rotamer_v1/config.json')['cases'] if c['track']=='train']
    scaling=read('results/benchmark/atlas_cluster_scaling_v1/config.json')
    canon={r['system']:r for r in read('data/splits/global_canonical.json')['systems'] if r['dataset']=='ATLAS'}
    sealed,accessions,hashes=sealed_sources();old={c['cluster'] for c in original}
    additions=[c for c in scaling['cases'] if c['cluster'] not in old and c['cluster'] in scaling['levels']['120']]
    additions.sort(key=lambda c:sha256(f"{s['seed']}:{c['cluster']}".encode()).digest())
    cases=[]
    for c in (original+additions)[:s['cohort']['max_clusters']]:
        row=canon[c['system']];assert_train(dict(row,track=c['track'],replica=c['replica']),sealed,accessions)
        if row['cluster']!=c['cluster']:raise ValueError('Canonical group identity changed')
        if digest(root/c['pdb'])!=c['pdb_sha256']:raise ValueError('Frozen PDB changed')
        ref=md.load_pdb(str(root/c['pdb']));queries=rot.native_queries(root,c)
        clean={k:c[k] for k in ('system','cluster','track','replica','pdb','pdb_sha256','seq_hash','xtc','xtc_stat')}
        sites=[dict(query=q,match=static_regions(ref,q)) for q in queries]
        cases.append(dict(**clean,initial_cohort=c['cluster'] in old,sites=sites))
    if len({c['cluster'] for c in cases})!=len(cases):raise ValueError('Duplicate training clusters')
    out=dict(spec_sha256=digest(SPEC),code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             source_guards=hashes,cases=cases,original_clusters=len(original),maximum_clusters=len(cases),
             static_site_counts=dict(Counter('matched' if x['match']['wrong'] else 'candidate_unmatched' if x['match']['candidate'] else 'no_candidate' for c in cases for x in c['sites'])),
             wall_seconds=time.perf_counter()-start,new_trajectory_reads=0,new_event_labels_read=0)
    write(BASE/'region_matches_v1.json',out)
    print('static',out['static_site_counts'],flush=True)


def cohort_counts(rows,mask=None):
    records=rows if mask is None else [r for r,m in zip(rows,mask,strict=True) if m]
    return dict(windows=len(records),clusters=len({r['cluster'] for r in records}),
                positives=sum(r['onset']<50 for r in records),event_clusters=len({r['cluster'] for r in records if r['onset']<50}))


def adequate(counts):
    rule=spec()['statistics']
    return counts['clusters']>=rule['minimum_clusters'] and counts['event_clusters']>=rule['minimum_event_clusters'] and counts['positives']>=rule['minimum_positive_windows']


def extract_cases(cases):
    root=Path(tomllib.loads(Path('configs/local.toml').read_text())['paths']['atlas'])
    sealed,accessions,_=sealed_sources();canon={r['system']:r for r in read('data/splits/global_canonical.json')['systems'] if r['dataset']=='ATLAS'}
    rows=[];all_origins=[];source_cost=[];series=[]
    for case in cases:
        check_budget();start=time.perf_counter();cpu=time.process_time()
        assert_train(dict(canon[case['system']],track=case['track'],replica=case['replica']),sealed,accessions)
        rep,stride=kernel.geometry(root,case)
        full=atlas.build_structure(rep,np.arange(0,rep.n_frames,stride));origins=list(coverage.window_origins(full.n_frames,21,50))
        prefix_ops_seconds=0.;label_seconds=0.
        for site in case['sites']:
            q,m=site['query'],site['match'];t0=time.perf_counter()
            theta,error=rot.read_trace(full,q);label_seconds+=time.perf_counter()-t0
            # Traces retained for fold-specific legacy dynamics fitting only.
            series.append(dict(cluster=case['cluster'],system=case['system'],query=q['id'],theta=theta.tolist()))
            for origin in origins:
                hslice=slice(origin-20,origin+1)
                prefix=replace(full,xyz_nm=full.xyz_nm[hslice].copy())
                p0=time.perf_counter();h,err=rot.read_trace(prefix,q);basin=rot.initial_basin(h)
                identity=dict(system=case['system'],cluster=case['cluster'],replica=1,track='train',query=q['id'],origin=origin)
                entry=dict(**identity,initial_basin=basin,has_candidate=m['candidate'] is not None,has_match=m['wrong'] is not None)
                if basin is None:
                    all_origins.append(dict(**entry,status='INELIGIBLE_ORIGIN'));continue
                if m['candidate'] is None:
                    all_origins.append(dict(**entry,status='NO_STATIC_CANDIDATE'));continue
                candidate=ops.execute(ops.parse_node(m['candidate']['node']),prefix)
                wrong=ops.execute(ops.parse_node(m['wrong']['node']),prefix) if m['wrong'] else None
                probe=np.array([ops.execute(ops.parse_node(node),prefix) if node else np.zeros(21) for node in m['probe_nodes']])
                available=[int(node is not None) for node in m['probe_nodes']]
                feature={a:layout_features(h,candidate,a).tolist() for a in ('A','B','C')}
                if wrong is not None:feature['D']=layout_features(h,wrong,'D').tolist()
                feature['E']=layout_features(h,probe,'E',available).tolist()
                prefix_ops_seconds+=time.perf_counter()-p0
                t0=time.perf_counter();future=theta[origin+1:origin+51];truth=rot.onsets(future,basin);hits=np.flatnonzero(truth)
                onset=int(hits[0]+1) if len(hits) else 50;label_seconds+=time.perf_counter()-t0
                rows.append(dict(**identity,initial_basin=basin,onset=onset,matched=wrong is not None,
                                 prefix=h.tolist(),features=feature,initial_cohort=case['initial_cohort']))
                all_origins.append(dict(**entry,status='ELIGIBLE_MATCHED' if wrong is not None else 'ELIGIBLE_UNMATCHED'))
        if coverage._tag(root/case['xtc'])!=case['xtc_stat']:raise ValueError('Source changed during extraction')
        source_cost.append(dict(system=case['system'],cluster=case['cluster'],frames=full.n_frames,native_stride=stride,
                                sampled_dt_ns=rep.dt_ns*stride,original_dt_ns=rep.dt_ns,xtc_stat=case['xtc_stat'],
                                wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,
                                feature_operator_seconds=prefix_ops_seconds,label_readout_seconds=label_seconds,
                                future_access='reference labels and fold-training dynamics only; feature functions receive exact21-frame prefixes'))
        print('extract',case['system'],len(rows),'rows',flush=True)
    return rows,all_origins,source_cost,series


def extract():
    check_budget();start=time.perf_counter();static=read(BASE/'region_matches_v1.json')
    if static['spec_sha256']!=digest(SPEC):raise ValueError('Spec changed after static freeze')
    initial=[c for c in static['cases'] if c['initial_cohort']]
    rows,origins,costs,series=extract_cases(initial)
    initial_counts=dict(full=cohort_counts(rows),matched=cohort_counts(rows,[r['matched'] for r in rows]))
    expand=not(adequate(initial_counts['full']) and adequate(initial_counts['matched']))
    if expand:
        extra=[c for c in static['cases'] if not c['initial_cohort']]
        r,o,c,se=extract_cases(extra);rows+=r;origins+=o;costs+=c;series+=se
    data=dict(spec_sha256=digest(SPEC),static_sha256=digest(BASE/'region_matches_v1.json'),rows=rows,series=series)
    with gzip.open(BASE/'features_v1.json.gz','xt') as f:json.dump(data,f,separators=(',',':'),allow_nan=False)
    out=dict(spec_sha256=digest(SPEC),static_sha256=digest(BASE/'region_matches_v1.json'),feature_sha256=digest(BASE/'features_v1.json.gz'),
             initial_counts=initial_counts,expansion_used=expand,expansion_cap=spec()['cohort']['max_clusters'],
             full=cohort_counts(rows),matched=cohort_counts(rows,[r['matched'] for r in rows]),
             all_registered_origins=origins,exclusions=dict(Counter(r['status'] for r in origins)),sources=costs,
             training_clusters_read=len(costs),sealed_native_access=0,wall_seconds=time.perf_counter()-start)
    write(BASE/'cohort_v1.json',out)
    print('coverage',out['full'],out['matched'],flush=True)


if __name__=='__main__':
    parser=ArgumentParser();parser.add_argument('stage',choices=['static','extract']);args=parser.parse_args()
    {'static':freeze_static,'extract':extract}[args.stage]()
