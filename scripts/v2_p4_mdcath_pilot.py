"""Frozen mdCATH T01 coarse-scale spatial/history search and temperature stress test."""
import itertools
import json
from hashlib import sha256
from pathlib import Path
import subprocess
from time import perf_counter

import h5py
import numpy as np

from prism import data
from prism.v2.dynamics import TokenDynamics, generate
from v2_mdcath_parallel import source
from v2_p2_atlas import ROOT, crps, fit_arrays, programs

OUT = ROOT / 'results/v2/p4'
STEM = 'mdcath_t01_coarse'
SPLIT_SHA = '71296e0013693548f477f8cd3685f72ca2b047fa20df116cf5c099c767d67679'
SEED = 20261127


def path(part):
    return OUT / f'{STEM}_{part}.json'


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def save(part, obj):
    with path(part).open('x') as f:
        json.dump(obj, f, allow_nan=False, separators=(',',':'))


def freeze():
    split = ROOT/'data/splits/global_canonical.json'
    inventory = ROOT/'results/v2/p0/dataset_inventory.json'
    if digest(split)!=SPLIT_SHA:
        raise ValueError('canonical split changed')
    rows = {r['system']:r for r in json.loads(inventory.read_bytes())['systems']['mdCATH']}
    cohort, used = {}, set()
    for fold,count in [('train',8),('validation',6),('test',8)]:
        eligible = []
        for rec in json.loads(split.read_bytes())['systems']:
            if rec['dataset']!='mdCATH' or rec['split']!=fold or not 60<=rec['n_residues']<=150:
                continue
            item = rows.get(rec['system'])
            files = {} if not item or item['error'] else {f['path'].split(':',1)[1]:f for f in item['files']}
            # Match exposure and absolute time across temperature tracks.
            reps = [files.get(f'{rec["system"]}/{t}/0') for t in (320,413)]
            if not all(f and not f['error'] and f['dt_ps']==1000 and f['n_frames']>=251 for f in reps):
                continue
            eligible.append(dict(rec,path=reps[0]['path'].split(':',1)[0]))
        ordered = sorted(eligible,key=lambda r:(sha256(f'{SEED}:{r["cluster"]}'.encode()).hexdigest(),r['system']))
        cohort[fold] = []
        for row in ordered:
            if row['cluster'] not in used:
                used.add(row['cluster'])
                cohort[fold].append(dict(row,source=source(row['path'])))
            if len(cohort[fold])==count:
                break
        if len(cohort[fold])!=count:
            raise RuntimeError(f'insufficient eligible {fold} clusters')
    return dict(canonical_split_sha256=SPLIT_SHA,inventory_sha256=digest(inventory), cohort=cohort, seed=SEED,
        source_selection='static 60–150 residues, R0 at 320 K and 413 K both >=251 frames; seeded cluster ranking',
        task='T01', targets=[[[1,5],[4,5]],[[2,5],[3,5]]], observations_ns=16, native_stride_ns=1,
        retained_history_frames=[1,2,4,8,16], prediction_ns=10, eval_spacing_frames=27, frames=251,
        budgets=[3,8,16,24,48], temperatures={'train':320,'validation':320,'test':[320,413]},
        samples=32,ridge=1e-4, candidate_mapping=['target','fixed','random'],
        selection='validation only; joint, H=1 first then H, best common shape with task-specific mappings',
        primary='protein-macro empirical CRPS in nm over the same windows and physical leads',
        cost='retained scalar-history count d*H, plus measured fit and free generation times; not measured bits',
        memory='same mapping, same W=16 and all common starts, compare H=1 with validation-selected H',
        matched_error='per-task validation target-only H=1 CRPS threshold; least actual dH attaining it; report transferred test errors, not refit')


def project(rec, temperature, cfg):
    if source(rec['path'])!=rec['source']:
        raise ValueError(f'changed HDF5 source: {rec["system"]}')
    replica = data.inspect_mdcath(rec['path'],temperature,0)
    if replica.system!=rec['system'] or replica.dt_ns!=1 or replica.n_frames<cfg['frames']:
        raise ValueError('trajectory metadata differs from frozen record')
    with h5py.File(replica.path,'r') as f:
        records = data.mdcath_pdb_records(data.md_group(f))
    ca = np.array([i for i,line in enumerate(records) if line[12:16].strip()=='CA'])
    if len(ca)!=rec['n_residues']:
        raise ValueError('CA count differs from static residue count')
    xyz = data.read_sample(replica,np.arange(cfg['frames'])).xyz_nm[:,ca].astype(float)
    _,_,metadata = programs(np.arange(len(ca)),cfg['targets'],cfg['seed'])
    values = {}
    for task,arm in itertools.product(range(2),cfg['candidate_mapping']):
        key = 'target_only_var' if arm=='target' else arm+'_single'
        pairs = np.asarray(metadata[f'{key}:{task}']['pairs_in_ca_order'])
        values[task,arm] = np.linalg.norm(xyz[:,pairs[:,0]]-xyz[:,pairs[:,1]],axis=-1)
    return values,metadata


def load(rows,temp,cfg):
    t = perf_counter()
    values, mappings = {},{}
    for rec in rows:
        values[rec['system']],mappings[rec['system']] = project(rec,temp,cfg)
    return values,mappings,perf_counter()-t


def evaluate(values, keys, models, cfg):
    results, timers, invalid = {}, {}, {}
    L, S = cfg['prediction_ns'],cfg['samples']
    for task,arm,h in sorted(keys):
        k = task,arm,h
        result = results[k] = {}
        seconds = 0.
        negative = 0
        for name,v in values.items():
            series = v[task,arm if arm!='persistence' else 'target']
            scores = []
            for i in range(cfg['observations_ns'],len(series)-L,cfg['eval_spacing_frames']):
                tick = perf_counter()
                if arm=='persistence':
                    paths = np.full((1,L),series[i,0])
                else:
                    paths = generate(models[k],series[i-h+1:i+1],L,S,np.random.SeedSequence([cfg['seed'],i,task]))[:,:,0]
                seconds += perf_counter()-tick
                if not np.isfinite(paths).all():
                    raise ValueError(f'nonfinite predictions: {name} {k} {i}')
                negative += int((paths<0).sum())
                scores.append(crps(paths,series[i+1:i+1+L,0]).tolist())
            result[name] = scores
        timers[label(k)] = seconds
        invalid[label(k)] = negative
    return results,timers,invalid


def label(k):
    return ':'.join(map(str,k))


def cost(k):
    return (1 if k[1] in ('target','persistence') else 3)*k[2]


def macros(scores):
    return {k:float(np.mean([np.mean(v) for v in by_system.values()])) for k,by_system in scores.items()}


def select(scores,cfg):
    eligible = {k:v for k,v in macros(scores).items() if k[1]!='persistence'}
    best = lambda keys: min(keys,key=lambda k:(eligible[k],cost(k),k))
    chosen = {}
    for b in cfg['budgets']:
        task_sets = [[k for k in eligible if k[0]==q and cost(k)<=b] for q in range(2)]
        joint = [best(ks) for ks in task_sets]
        first = [best(k for k in ks if k[2]==1) for ks in task_sets]
        sequential = [best(k for k in ks if k[1]==p[1]) for ks,p in zip(task_sets,first,strict=True)]
        common = [[best(k for k in ks if (cost(k)//k[2],k[2])==shape) for ks in task_sets]
                  for shape in sorted({(cost(k)//k[2],k[2]) for k in task_sets[0]})]
        fixed = min(common,key=lambda ks:(sum(eligible[k] for k in ks),sum(cost(k) for k in ks),ks))
        chosen[str(b)] = dict(joint=joint,sequential=sequential,fixed_shape=fixed,
                             same_mapping_h1=[(q,a,1) for q,a,_ in joint])
    chosen['matched_error'] = {}
    for q in range(2):
        target = eligible[q,'target',1]
        admissible = [k for k,v in eligible.items() if k[0]==q and v<=target]
        chosen['matched_error'][str(q)] = dict(threshold_nm=target,
            least_cost=min(admissible,key=lambda k:(cost(k),eligible[k],k)),
            least_cost_context=(min([k for k in admissible if k[1]!='target'],
                key=lambda k:(cost(k),eligible[k],k),default=None)))
    return chosen


def main():
    start = perf_counter()
    if path('raw').exists() or path('selection').exists():
        raise FileExistsError('existing experiment artifacts')
    cfg = freeze()
    if path('config').exists():
        if json.loads(path('config').read_bytes())!=cfg:
            raise ValueError('existing cohort differs from new freeze')
    else:
        save('config',cfg)
    print('Frozen mdCATH cohort',digest(path('config')),flush=True)
    train, train_maps, train_s = load(cfg['cohort']['train'],320,cfg)
    models, fit = {},{}
    for q,a,h in itertools.product(range(2),cfg['candidate_mapping'],cfg['retained_history_frames']):
        tick = perf_counter()
        x,y = fit_arrays([v[q,a] for v in train.values()],h)
        models[q,a,h] = TokenDynamics.fit(x,y,ridge=cfg['ridge'])
        fit[label((q,a,h))] = dict(seconds=perf_counter()-tick,windows=len(x),history_ns=h-1,scalars=cost((q,a,h)))
    validation, val_maps, val_s = load(cfg['cohort']['validation'],320,cfg)
    persist = [(q,'persistence',1) for q in range(2)]
    scores, val_generation, val_negative = evaluate(validation,[*models,*persist],models,cfg)
    choices = select(scores,cfg)
    save('selection',dict(config_sha256=digest(path('config')), choices=choices,
         validation_crps={label(k):v for k,v in macros(scores).items()}))
    print('Locked choices before opening test trajectories',digest(path('selection')),flush=True)
    keys = set(persist)|{(q,'target',1) for q in range(2)}
    for b in cfg['budgets']:
        keys.update(k for ks in choices[str(b)].values() for k in ks)
    for case in choices['matched_error'].values():
        keys.update(case[k] for k in ('least_cost','least_cost_context') if case[k] is not None)
    tracks = {}
    for temp in cfg['temperatures']['test']:
        values,maps,elapsed = load(cfg['cohort']['test'],temp,cfg)
        test,gen,neg = evaluate(values,keys,models,cfg)
        tracks[temp] = dict(scores={label(k):v for k,v in test.items()},mean={label(k):v for k,v in macros(test).items()},
                            mapping=maps,load_projection_s=elapsed,generation_s=gen,negative_target_samples=neg)
        print(temp,tracks[temp]['mean'],flush=True)
    files = [Path(__file__).resolve(),ROOT/'scripts/v2_p2_atlas.py',ROOT/'scripts/v2_mdcath_parallel.py',ROOT/'prism/data.py',
             ROOT/'prism/v2/dynamics.py',ROOT/'prism/v2/operators.py']
    save('raw',dict(config_sha256=digest(path('config')),selection_sha256=digest(path('selection')),
        head=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        source_sha256={str(p.relative_to(ROOT)):digest(p) for p in files},train_mapping=train_maps,
        train_load_projection_s=train_s,fit=fit, validation=dict(scores={label(k):v for k,v in scores.items()},
        mapping=val_maps,load_projection_s=val_s,generation_s=val_generation,negative_target_samples=val_negative),
        test=tracks,elapsed_s=perf_counter()-start,failures=[]))
    print('Raw',digest(path('raw')),flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        import traceback
        if not path('failure').exists():
            save('failure',dict(error=type(exc).__name__,detail=str(exc),traceback=traceback.format_exc()))
        raise
