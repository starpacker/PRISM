"""Read-only per-layout prefix projection benchmark, separate from model fitting."""
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import gzip
import json
import time
import tomllib

import numpy as np
from threadpoolctl import threadpool_limits
from scripts import v5_atlas_nonlocal_gap as g


def project(prefix,site,arm):
    m=site['match'];q=site['query'];n=21 if arm in ('A','E') else 14
    retained=replace(prefix,xyz_nm=prefix.xyz_nm[-n:])
    theta,error=g.rot.read_trace(retained,q)
    h=theta if n==21 else np.r_[np.zeros(7),theta]
    if arm in ('A','B'):return g.layout_features(h,None,arm)
    if arm in ('C','D'):
        node=m['candidate' if arm=='C' else 'wrong']['node']
        aux=g.ops.execute(g.ops.parse_node(node),retained)
        return g.layout_features(h,np.r_[np.zeros(7),aux],arm)
    aux=np.array([g.ops.execute(g.ops.parse_node(node),retained) if node else np.zeros(21) for node in m['probe_nodes']])
    return g.layout_features(h,aux,arm,[int(node is not None) for node in m['probe_nodes']])


def run(matched_only=False):
    g.check_budget();start=time.perf_counter();cpu=time.process_time()
    root=Path(tomllib.loads(Path('configs/local.toml').read_text())['paths']['atlas'])
    static=g.read(g.BASE/'region_matches_v1.json')
    with gzip.open(g.BASE/'features_v1.json.gz','rt') as f:data=json.load(f)
    bysystem=defaultdict(list)
    for r in data['rows']:
        if not matched_only or r['matched']:bysystem[r['system']].append(r)
    totals={a:dict(wall_seconds=0.,cpu_seconds=0.,calls=0,max_abs_feature_error=0.,max_all_atom_input_prefix_bytes=0,min_operator_coordinate_floats_per_origin=0) for a in g.ARMS}
    loads=[]
    with threadpool_limits(limits=2):
        for case in static['cases']:
            if case['system'] not in bysystem:continue
            g.check_budget();t0=time.perf_counter();c0=time.process_time()
            rep,stride=g.kernel.geometry(root,case);full=g.atlas.build_structure(rep,np.arange(0,rep.n_frames,stride))
            loads.append(dict(system=case['system'],wall_seconds=time.perf_counter()-t0,cpu_seconds=time.process_time()-c0,
                              full_shared_xyz_bytes=full.xyz_nm.nbytes,all_atoms=len(full.atom_name),frames=full.n_frames))
            sites={s['query']['id']:s for s in case['sites']}
            for row in bysystem[case['system']]:
                o=row['origin'];site=sites[row['query']];prefix=replace(full,xyz_nm=full.xyz_nm[o-20:o+1])
                for arm,expected in row['features'].items():
                    t0=time.perf_counter();c0=time.process_time();values=project(prefix,site,arm)
                    elapsed=time.perf_counter()-t0;cpus=time.process_time()-c0
                    error=float(np.max(np.abs(values-expected)))
                    if error>1e-10:raise ValueError(f'Prefix-only layout differs from fitted features:{case["system"]}:{row["query"]}:{arm}:{error}')
                    n=21 if arm in ('A','E') else 14
                    leaves=4
                    if arm in ('C','D'):leaves+=len(site['match']['candidate' if arm=='C' else 'wrong']['atom_indices'])
                    if arm=='E':
                        residues=set(i for r in site['match']['regions'][:4] for i in r['residues'])
                        residues.update(site['query']['residue']+d for d,node in zip((-2,2),site['match']['probe_nodes'][-2:],strict=True) if node is not None)
                        leaves+=len(residues)
                    totals[arm]['wall_seconds']+=elapsed;totals[arm]['cpu_seconds']+=cpus;totals[arm]['calls']+=1
                    totals[arm]['max_abs_feature_error']=max(totals[arm]['max_abs_feature_error'],error)
                    totals[arm]['max_all_atom_input_prefix_bytes']=max(totals[arm]['max_all_atom_input_prefix_bytes'],n*len(full.atom_name)*3*8)
                    totals[arm]['min_operator_coordinate_floats_per_origin']+=n*leaves*3
            print('cost',case['system'],flush=True)
    out=dict(spec_sha256=g.digest(g.SPEC),feature_archive_sha256=g.digest(g.BASE/'features_v1.json.gz'),per_arm=totals,source_loads=loads,
             wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,
             methodology='Single measured projection pass per legal layout/prefix, same implementation/operators, min14 or21 permitted frames. Benchmark input uses views into shared source all-atom cache; read-only raw-source reads and shared allocation charged separately. No independent per-layout native-I/O saving measured.',
             source_role='same already-authorized92 R1 training sources; no new cluster expansion or future-label read')
    out['scope']='matched77 identical origins all arms' if matched_only else 'full1772, D matched77 only'
    g.write(g.BASE/('feature_costs_matched_v1.json' if matched_only else 'feature_costs_v1.json'),out)
    print('feature cost complete',out['wall_seconds'],flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--matched-only',action='store_true');run(parser.parse_args().matched_only)
