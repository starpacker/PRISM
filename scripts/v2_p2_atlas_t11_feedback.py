"""Paired generated-lag feedback ablation; no new tuning or test-fold access."""
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib

import numpy as np

from prism.v2.feedback import generate_ablated
from v2_p2_atlas_t11_replay import (ROOT, OUT, PREFIX, COHORT, COVERAGE, PARENT,
    digest, write, project, fit_arrays, dynamics, crps, onset_cdf, summarize)

ARMS = {'joint': (), 'cut_distance_to_rg': ((1,0),(2,0)),
        'cut_rg_to_distance': ((0,1),(0,2)), 'cut_both': ((1,0),(2,0),(0,1),(0,2))}
REPLAY = 'cd7070ef616fb034a7a8507a07eb4f126441951b564cbdc76c420b138bc97e46'
DEST = OUT / 'atlas_t11_expanded_feedback'


def artifact(suffix):
    return DEST.with_name(f'{DEST.name}_{suffix}.json')


def main():
    start = perf_counter()
    paths = (OUT/'atlas_t11_dev_config.json', PREFIX.with_name(PREFIX.name+'_config.json'),
             PREFIX.with_name(PREFIX.name+'_coverage.json'), PREFIX.with_name(PREFIX.name+'_replay_raw.json'))
    for path,sha in zip(paths,(PARENT,COHORT,COVERAGE,REPLAY),strict=True):
        if digest(path) != sha:
            raise ValueError(f'artifact changed: {path}')
    c, _, coverage, replay = (json.loads(p.read_bytes()) for p in paths)
    if digest(ROOT/'data/splits/global_canonical.json') != c['canonical_split_sha256']:
        raise ValueError('split mismatch')
    cfg = dict(cohort=COHORT, coverage=COVERAGE, parent=PARENT, replay=REPLAY,
        scope='same already-scored development windows; diagnostic only',
        primary='time-dependent T11 Brier, paired against unchanged joint VAR, bootstrap by protein',
        arms={k:[list(edge) for edge in v] for k,v in ARMS.items()},
        intervention='omit selected centered predictor contributions for generated lags only; retain observed lag contributions and fitted innovations')
    if artifact('raw').exists() or artifact('summary').exists():
        raise FileExistsError(DEST)
    if artifact('config').exists():
        if json.loads(artifact('config').read_bytes()) != cfg:
            raise ValueError('frozen ablation protocol differs')
    else:
        write(artifact('config'),cfg)
    dataset = tomllib.loads((ROOT/'configs/local.toml').read_text())['paths']['atlas']
    h,L,members = (c[k] for k in ('history_frames','horizon_frames','rollout_samples'))
    tick = perf_counter()
    training = [project(dataset,s,c['cohort']['train']['replicas'][0],c)
                for s in c['cohort']['train']['systems']]
    timings = {'training_projection':perf_counter()-tick,'evaluation_projection':0.}
    models = {}
    tick = perf_counter()
    for seed in c['seeds']:
        x,y = fit_arrays([p[seed]['cross_task_joint'] for p in training],h,c['training_window_step_frames'])
        models[seed] = dynamics.TokenDynamics.fit(x,y,ridge=c['ridge'])
    timings['fit'] = perf_counter()-tick
    timings.update({arm:0. for arm in ARMS})
    prior = {(r['system'],r['start'],r['seed']):r for r in replay['rows'] if r['arm']=='cross_task_joint'}
    rows, failures = [], []
    for item in coverage['rows']:
        system,rep = item['system'],item['replica']
        if not item['at_risk']:
            continue
        try:
            tick = perf_counter()
            values = project(dataset,system,rep,c)
            timings['evaluation_projection'] += perf_counter()-tick
            for label in item['labels']:
                s = label['start_grid_frame']
                j = s-h+1
                for seed,model in models.items():
                    reference = prior[system,s,seed]
                    series = values[seed]['cross_task_joint']
                    initial = series[j:s+1].copy()
                    rng = np.random.SeedSequence([seed,rep,j])
                    first = None
                    for arm,edges in ARMS.items():
                        tick = perf_counter()
                        free = generate_ablated(model,initial,L,members,rng,edges)
                        timings[arm] += perf_counter()-tick
                        if first is None:
                            first = free[:,0].copy()
                        if not np.isfinite(free).all() or not np.array_equal(free[:,0],first):
                            raise ValueError(f'invalid first-step pairing: {s} {seed} {arm}')
                        cdf = onset_cdf(free[:,:,0],item['threshold_nm']).tolist()
                        score = crps(free[:,:,0],series[s+1:s+1+L,0]).tolist()
                        if arm=='joint' and (cdf!=reference['cdf'] or score!=reference['free_crps']):
                            raise ValueError(f'unchanged joint does not reproduce replay: {s} {seed}')
                        rows.append(dict(system=system,start=s,seed=seed,arm=arm,cdf=cdf,
                            truth=reference['truth'],free_crps=score,reset_crps=reference['reset_crps']))
        except Exception as exc:
            failures.append(dict(system=system,error=type(exc).__name__,detail=str(exc)))
    sources = [Path(__file__).resolve(), ROOT/'prism/v2/feedback.py', ROOT/'scripts/v2_p2_atlas_t11_replay.py',
               *(ROOT/k for k in replay['source_sha256'] if k!='scripts/v2_p2_atlas_t11_replay.py')]
    with artifact('raw').open('x') as f:
        json.dump(dict(config_sha256=digest(artifact('config')), head=subprocess.check_output(
            ['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
            source_sha256={str(p.relative_to(ROOT)):digest(p) for p in sources}, rows=rows,
            failures=failures, timings_s=timings,elapsed_s=perf_counter()-start), f, allow_nan=False,separators=(',',':'))
    if failures or len(rows)!=len(prior)*len(ARMS):
        raise RuntimeError(f'incomplete ablation; see {artifact("raw")}')
    # Reuse the locked protein-level aggregator. The renaming selects its reference only.
    report = summarize([dict(r,arm='target_history') if r['arm']=='joint' else r for r in rows])
    report['joint'] = report.pop('target_history')
    for arm,r in report.items():
        print(arm,r['ibs'],r['paired_ibs_delta'],np.mean(r['free_crps']),r['free_crps'][-1],flush=True)
        r['unchanged_model_reset_crps'] = r.pop('reset_crps')
    write(artifact('summary'),dict(results=report,raw_sha256=digest(artifact('raw')),timings_s=timings))


if __name__=='__main__':
    main()
