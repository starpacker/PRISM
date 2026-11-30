"""Replay the frozen T11 VAR controls on the expanded unseen development cohort."""
from collections import defaultdict
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib

import numpy as np

from v2_p2_atlas import ROOT, OUT, atlas, compile_mapping, crps, dynamics, fit_arrays, programs
from v2_p2_atlas_dev_one_step import reset_predictions
from v2_p2_atlas_t11_dev import onset_cdf
from v2_p2_atlas_t11_coverage import PARENT, PARENT_COVERAGE, digest, write

PREFIX = OUT / 'atlas_t11_expanded_dev'
COHORT = 'cb7ad69401c4275638f82b31e9773d3d2053fe5be6755eaa9c1e896c1d741a74'
COVERAGE = 'd1f35a18bb9c23d4a0c550bb32a09d4127226aac6ed5b8713e8e4a3f3fb451d6'
BOOTSTRAP_SEED = 20261128
ARMS = ('target_history','fixed_same_dimension_single','random_same_dimension_single','cross_task_joint')


def project(dataset, system, rep, c):
    replica, = atlas.discover(dataset, [system], (rep,))
    grid = c['stride_ns']
    stride = round(grid / replica.dt_ns)
    if stride < 1 or not np.isclose(stride * replica.dt_ns, grid, rtol=0, atol=1e-8):
        raise ValueError(f'wrong time grid: {system}')
    st = atlas.build_structure(replica, np.arange(0, replica.n_frames, stride))
    rg = compile_mapping({'variables':[{'id':'rg','node':{'op':'gyration'}}]}).project(st)
    ca = st.residue_index[st.atom_name == 'CA']
    values = {}
    for seed in c['seeds']:
        spec, cols, _ = programs(ca,c['target_pair_fractions'],seed)
        d = spec.project(st)
        values[seed] = dict(zip(ARMS, [rg, *[np.column_stack((rg,d[:,indices])) for indices in
            ([cols['fixed_single',i][1] for i in (0,1)], [cols['random_single',i][1] for i in (0,1)],
             [cols['target_only_var',i][0] for i in (0,1)])]], strict=True))
    return values


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['arm'],r['system']].append(r)
    systems = sorted({s for _,s in groups})
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(len(systems), size=(10000,len(systems)))
    scores = {}
    for arm in sorted({a for a,_ in groups}):
        scores[arm] = {}
        for system in systems:
            block = groups[arm,system]
            scores[arm][system] = dict(brier=np.mean([(np.array(r['cdf'])-r['truth'])**2 for r in block],axis=0),
                **{k:np.mean([r[k] for r in block],axis=0) for k in ('free_crps','reset_crps') if k in block[0]})
    result = {}
    for arm in scores:
        curves = np.stack([scores[arm][s]['brier'] for s in systems])
        gap = curves.mean(axis=1)-np.array([scores['target_history'][s]['brier'].mean() for s in systems])
        result[arm] = dict(ibs=float(curves.mean()), brier_by_lead=curves.mean(axis=0).tolist(),
            protein_ibs=dict(zip(systems,curves.mean(axis=1).tolist())),
            paired_ibs_delta=[float(gap.mean()), *np.quantile(gap[draws].mean(axis=1),[.025,.975]).tolist()])
        for key in ('free_crps','reset_crps'):
            if key in scores[arm][systems[0]]:
                result[arm][key] = np.mean([scores[arm][s][key] for s in systems],axis=0).tolist()
    return result


def main():
    start = perf_counter()
    parent = OUT/'atlas_t11_dev_config.json'
    prior = OUT/'atlas_t11_dev_coverage.json'
    cohort_path = PREFIX.with_name(PREFIX.name+'_config.json')
    coverage_path = PREFIX.with_name(PREFIX.name+'_coverage.json')
    for path, expected in ((parent,PARENT),(prior,PARENT_COVERAGE),(cohort_path,COHORT),(coverage_path,COVERAGE)):
        if digest(path) != expected:
            raise ValueError(f'artifact digest mismatch: {path}')
    c, cohort, coverage = (json.loads(p.read_bytes()) for p in (parent,cohort_path,coverage_path))
    if digest(ROOT/'data/splits/global_canonical.json') != c['canonical_split_sha256']:
        raise ValueError('split mismatch')
    cfg = dict(parent=PARENT, cohort=COHORT, coverage=COVERAGE, scope='development replay only',
        models='same initial six R1 training trajectories, mappings, VAR, seeds and hyperparameters as T11 pilot',
        primary='T11 time-dependent Brier averaged equally over risk windows within protein, then proteins',
        diagnostic='paired free versus true-history reset Rg CRPS; reset is not a survival prediction',
        contrast='cross_task_joint minus target_history IBS', bootstrap_seed=BOOTSTRAP_SEED,
        bootstrap_draws=10000, bootstrap_unit='protein', controls=list(ARMS)+['persistence','train_only_event_climatology'])
    config = PREFIX.with_name(PREFIX.name+'_replay_config.json')
    raw = PREFIX.with_name(PREFIX.name+'_replay_raw.json')
    summary = PREFIX.with_name(PREFIX.name+'_replay_summary.json')
    if raw.exists() or summary.exists():
        raise FileExistsError('existing replay')
    if config.exists():
        if json.loads(config.read_bytes()) != cfg:
            raise ValueError('existing protocol differs')
    else:
        write(config,cfg)
    dataset = tomllib.loads((ROOT/'configs/local.toml').read_text())['paths']['atlas']
    h,L,members = (c[k] for k in ('history_frames','horizon_frames','rollout_samples'))
    leads = np.arange(1,L)
    training, train_events = [], []
    for system in c['cohort']['train']['systems']:
        rep, = c['cohort']['train']['replicas']
        training.append(project(dataset,system,rep,c))
        rg = training[-1][c['seeds'][0]]['target_history'][:,0]
        threshold = next(r['threshold_nm'] for r in json.loads(prior.read_bytes())['rows']
                        if r['track']=='train' and r['system']==system)
        for j in range(0,len(rg)-h-L+1,c['evaluation_window_step_frames']):
            if rg[j+h-1] <= threshold:
                train_events.append(onset_cdf(rg[None,j+h:j+h+L],threshold))
    climate = np.mean(train_events,axis=0)
    models,timers = {}, defaultdict(float)
    for seed in c['seeds']:
        for arm in ARMS:
            tick = perf_counter()
            x,y = fit_arrays([p[seed][arm] for p in training],h,c['training_window_step_frames'])
            models[seed,arm] = dynamics.TokenDynamics.fit(x,y,ridge=c['ridge'])
            timers[arm+'_fit_s'] += perf_counter()-tick
    rows,failures = [],[]
    for item in coverage['rows']:
        system,rep = item['system'],item['replica']
        if not item['at_risk']:
            continue
        threshold = item['threshold_nm']
        try:
            tick = perf_counter()
            values = project(dataset,system,rep,c)
            timers['eval_load_and_project_s'] += perf_counter()-tick
            for label in item['labels']:
                s = label['start_grid_frame']
                truth = (leads >= round(label['event_time_ns']/c['stride_ns'])) & label['event']
                base = dict(system=system,start=s,truth=truth.tolist())
                for arm,p in [('persistence',np.zeros(L-1)),('train_only_event_climatology',climate)]:
                    rows.append(dict(base,arm=arm,cdf=p.tolist()))
                for (seed,arm),model in models.items():
                    series = values[seed][arm]
                    j = s-h+1
                    rng = np.random.SeedSequence([seed,rep,j])
                    tick = perf_counter()
                    free = dynamics.generate(model,series[j:s+1].copy(),L,members,seed=rng)
                    timers[arm+'_free_s'] += perf_counter()-tick
                    tick = perf_counter()
                    reset = reset_predictions(model,series,j,h,L,members,rng)
                    timers[arm+'_reset_s'] += perf_counter()-tick
                    future = series[s+1:s+1+L,0]
                    if (not np.isfinite(free).all() or not np.isfinite(reset).all()
                            or not np.array_equal(free[:,0],reset[:,0]) or series[s,0]>threshold
                            or not np.array_equal(onset_cdf(future[None,:],threshold),truth)):
                        raise ValueError(f'prediction/coverage mismatch at window {s}, {arm}, {seed}')
                    rows.append(dict(base,arm=arm,seed=seed,cdf=onset_cdf(free[:,:,0],threshold).tolist(),
                        free_crps=crps(free[:,:,0],future).tolist(), reset_crps=crps(reset[:,:,0],future).tolist()))
        except Exception as exc:
            failures.append(dict(system=system,error=type(exc).__name__,detail=str(exc)))
    files = [Path(__file__).resolve(), *sorted((ROOT/'scripts').glob('v2_p2_atlas*.py')),
             ROOT/'prism/data.py', *sorted((ROOT/'prism/v2').glob('*.py'))]
    with raw.open('x') as f:
        json.dump(dict(config_sha256=digest(config),head=subprocess.check_output(['git','-C',str(ROOT),
            'rev-parse','HEAD'],text=True).strip(),source_sha256={str(p.relative_to(ROOT)):digest(p) for p in files},
            failures=failures,rows=rows,timings_s=dict(timers),elapsed_s=perf_counter()-start),f,
            allow_nan=False,separators=(',',':'))
    if failures or len(rows) != coverage['totals']['at_risk']*(2+len(models)):
        raise RuntimeError(f'incomplete replay; see {raw}')
    report = summarize(rows)
    write(summary,dict(results=report,raw_sha256=digest(raw),timings_s=dict(timers)))
    for arm,v in report.items():
        print(arm, v['ibs'],v['paired_ibs_delta'])


if __name__ == '__main__':
    main()
