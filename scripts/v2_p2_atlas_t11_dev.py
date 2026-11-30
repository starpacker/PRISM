"""Frozen development-only T11 event rollout and cross-family diagnostic."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib
import traceback

import numpy as np

from prism.v2.labels import label_future
from prism.v2.taskspec import parse_task
from v2_p2_atlas import ROOT, OUT, atlas, compile_mapping, crps, dynamics, fit_arrays, programs
from v2_p2_atlas_dev_one_step import reset_predictions

PREFIX = OUT / 'atlas_t11_dev'
DIGEST = 'f5bf11033b6e19dd945d9efefb144e07e847d748241c62a01e28205702a4ae55'
TRACKS = ('train', 'validation_seen', 'validation_unseen')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(suffix, payload):
    path = PREFIX.with_name(f'{PREFIX.name}_{suffix}.json')
    with path.open('x') as stream:
        json.dump(payload, stream, allow_nan=False, separators=(',', ':'))
    print(path, digest(path), flush=True)


def onset_cdf(paths, threshold):
    """Ensemble probability of completed two-frame dwell starting by each lead."""
    above = np.asarray(paths) > threshold
    return np.logical_or.accumulate(above[:, :-1] & above[:, 1:], axis=1).mean(axis=0)


def starts(values, h, length, step):
    return range(0, len(values) - h - length + 1, step)


def summarize(rows):
    tracks = {}
    for track in TRACKS[1:]:
        arms = defaultdict(lambda: defaultdict(list))
        for row in rows:
            if row['track'] == track:
                arms[row['arm']][row['system']].append(row)
        tracks[track] = result = {}
        for arm, proteins in arms.items():
            scores = {}
            for system, block in proteins.items():
                p = np.mean([(np.asarray(r['cdf']) - r['truth']) ** 2 for r in block], axis=0)
                scores[system] = p
            curve = np.mean(list(scores.values()), axis=0)
            entry = dict(ibs=float(curve.mean()), brier_by_lead=curve.tolist(),
                         protein_ibs={k: float(v.mean()) for k,v in scores.items()})
            if 'free_crps_nm' in next(iter(proteins.values()))[0]:
                for key in ('free_crps_nm', 'reset_crps_nm'):
                    entry[key] = np.mean([np.mean([r[key] for r in b], axis=0)
                                          for b in proteins.values()], axis=0).tolist()
            result[arm] = entry
        reference = result.get('target_history', {}).get('protein_ibs', {})
        for entry in result.values():
            entry['paired_ibs_delta_vs_target_history'] = {k: v - reference[k]
                for k,v in entry['protein_ibs'].items() if k in reference}
    return tracks


def main():
    t0 = perf_counter()
    path = PREFIX.with_name(PREFIX.name + '_config.json')
    if digest(path) != DIGEST:
        raise ValueError('frozen T11 configuration mismatch')
    c = json.loads(path.read_bytes())
    if digest(ROOT / 'data/splits/global_canonical.json') != c['canonical_split_sha256']:
        raise ValueError('canonical split mismatch')
    if digest(OUT / 'atlas_t01_pilot_config.json') != c['pilot_config_sha256']:
        raise ValueError('parent protocol mismatch')
    for suffix in ('coverage', 'raw', 'summary', 'failure'):
        if PREFIX.with_name(f'{PREFIX.name}_{suffix}.json').exists():
            raise FileExistsError(f'existing run artifact: {suffix}')
    if set(c['cohort']) != set(TRACKS):
        raise ValueError('unexpected development tracks')
    dataset = tomllib.loads((ROOT / 'configs/local.toml').read_text())['paths']['atlas']
    h, length, members = (c[k] for k in ('history_frames', 'horizon_frames', 'rollout_samples'))
    grid, spacing = c['stride_ns'], c['evaluation_window_step_frames']
    rg_node = {'op': 'gyration'}
    rg_map = compile_mapping({'variables': [{'id': 'rg', 'node': rg_node}]})
    structures, rg, scales, inputs = {}, {}, {}, []
    for track in TRACKS:
        for system in c['cohort'][track]['systems']:
            for rep in c['cohort'][track]['replicas']:
                before = perf_counter()
                replica, = atlas.discover(dataset, [system], (rep,))
                stride = round(grid / replica.dt_ns)
                if stride < 1 or not np.isclose(stride * replica.dt_ns, grid, rtol=0, atol=1e-8):
                    raise ValueError(f'incompatible sampling grid: {system} R{rep}')
                frames = np.arange(0, replica.n_frames, stride)
                case = (track, system, rep)
                structure = structures[case] = atlas.build_structure(replica, frames)
                rg[case] = rg_map.project(structure)[:, 0]
                n_ca = int(np.count_nonzero(structure.atom_name == 'CA'))
                if not n_ca or not np.isfinite(rg[case]).all():
                    raise ValueError(f'invalid topology or Rg: {case}')
                scales[case] = n_ca ** (1 / 3)
                inputs.append(dict(track=track, system=system, replica=rep, n_ca=n_ca, frames=len(frames),
                                   native_dt_ns=replica.dt_ns, load_and_rg_s=perf_counter()-before))
    train = [case for case in rg if case[0] == 'train']
    q = float(np.quantile(np.concatenate([rg[k] / scales[k] for k in train]),
                         c['threshold']['quantile'], method='linear'))
    coverage, windows = [], {}
    for case, series in rg.items():
        threshold = q * scales[case]
        task = parse_task(dict(id='T11', observable=rg_node, prediction=dict(type='first_passage',
            threshold=threshold, direction=c['threshold']['direction'], dwell_ns=c['threshold']['dwell_ns'],
            unit='nm', horizon_ns=c['horizon_ns']), protocol=dict(stride_ns=grid,
            observed_history_ns=c['history_ns'])))
        if (task.protocol.history_frames, task.horizon_frames, task.dwell_frames) != (h, length, 2):
            raise ValueError('inconsistent T11 time grid')
        candidates = starts(series, h, length, spacing)
        windows[case] = usable = []
        for j in candidates:
            s = j + h - 1
            if series[s] > threshold:
                continue
            label = label_future(task, series, s)
            lead = label.event_frame - s if label.event else None
            target = np.arange(1, length) >= (lead if lead is not None else length)
            usable.append((j, lead, target))
        coverage.append(dict(track=case[0], system=case[1], replica=case[2], threshold_nm=threshold,
                             task_hash=task.hash, total=len(candidates), at_risk=len(usable),
                             events=sum(lead is not None for _,lead,_ in usable)))
    save('coverage', dict(config_sha256=DIGEST, training_quantile_nm=q, inputs=inputs, rows=coverage))
    for track in TRACKS:
        block = [r for r in coverage if r['track'] == track]
        print(track, {k:sum(r[k] for r in block) for k in ('total','at_risk','events')}, flush=True)
    train_truth = [truth for k in train for _,_,truth in windows[k]]
    if not train_truth or not any(windows[k] for k in windows if k[0] != 'train'):
        print('Insufficient at-risk coverage; no models fit', flush=True)
        return
    climate = np.mean(train_truth, axis=0)
    rows, distance_rows, fits, mappings = [], [], [], []
    for case, cases in windows.items():
        if case[0] == 'train':
            continue
        for j, lead, truth in cases:
            for arm, cdf in [('persistence', np.zeros_like(climate)), ('train_only_event_climatology', climate)]:
                rows.append(dict(track=case[0], system=case[1], replica=case[2], start=j+h-1,
                    arm=arm, seed=None, event_lead=lead, truth=truth.tolist(), cdf=cdf.tolist()))
    for seed in c['seeds']:
        projected = {}
        for case, structure in structures.items():
            ca = structure.residue_index[structure.atom_name == 'CA']
            spec, cols, meta = programs(ca, c['target_pair_fractions'], seed)
            dist = spec.project(structure)
            single = lambda arm: [cols[(arm, 0)][1], cols[(arm, 1)][1]]
            targets = [cols[('target_only_var', i)][0] for i in (0, 1)]
            r = rg[case][:, None]
            projected[case] = {'target_history': r,
                'fixed_same_dimension_single': np.column_stack((r, dist[:, single('fixed_single')])),
                'random_same_dimension_single': np.column_stack((r, dist[:, single('random_single')])),
                'cross_task_joint': np.column_stack((r, dist[:, targets])),
                't01_distance_pair': dist[:, targets]}
            mappings.append(dict(case=case, seed=seed, rg_hash=rg_map.hash, distance_pool_hash=spec.hash,
                distance_mapping=meta, columns={a:v for a,v in [('fixed',single('fixed_single')),
                ('random',single('random_single')),('targets',targets)]}))
        for arm in next(iter(projected.values())):
            tick = perf_counter()
            x,y = fit_arrays([projected[k][arm] for k in train], h, c['training_window_step_frames'])
            model = dynamics.TokenDynamics.fit(x,y,ridge=c['ridge'])
            fit = dict(arm=arm, seed=seed, windows=len(x), dim=x.shape[-1], history=h,
                       fit_s=perf_counter()-tick, free_s=0., reset_s=0., generation_calls=0)
            fits.append(fit)
            for case, arm_values in projected.items():
                values = arm_values[arm]
                if case[0] == 'train':
                    continue
                eligible = {j:(lead, truth) for j,lead,truth in windows[case]}
                # Distance-task controls use all the common nonoverlapping windows.
                indices = starts(values,h,length,spacing) if arm in ('cross_task_joint','t01_distance_pair') else eligible
                for j in indices:
                    stream = np.random.SeedSequence([seed, case[2], j])
                    tick = perf_counter()
                    free = dynamics.generate(model, values[j:j+h].copy(), length, members, seed=stream)
                    fit['free_s'] += perf_counter()-tick
                    fit['generation_calls'] += 1
                    tick = perf_counter()
                    reset = reset_predictions(model, values, j, h, length, members, stream)
                    fit['reset_s'] += perf_counter()-tick
                    if not np.isfinite(free).all() or not np.isfinite(reset).all() or not np.array_equal(free[:,0],reset[:,0]):
                        raise ValueError(f'invalid paired predictions: {case} {arm} {j}')
                    future = values[j+h:j+h+length]
                    common = dict(track=case[0], system=case[1], replica=case[2], start=j+h-1, seed=seed,arm=arm)
                    if arm != 't01_distance_pair' and j in eligible:
                        lead,truth = eligible[j]
                        rows.append(dict(common,event_lead=lead,truth=truth.tolist(),
                            cdf=onset_cdf(free[:,:,0],q*scales[case]).tolist(),
                            free_crps_nm=crps(free[:,:,0],future[:,0]).tolist(),
                            reset_crps_nm=crps(reset[:,:,0],future[:,0]).tolist(),
                            free_negative_fraction=float((free[:,:,0] < 0).mean())))
                    if arm in ('cross_task_joint','t01_distance_pair'):
                        offset = int(arm == 'cross_task_joint')
                        distance_rows.append(dict(common, **{mode+'_crps_nm': [crps(paths[:,:,i],future[:,i]).tolist()
                            for i in (offset,offset+1)] for mode,paths in [('free',free),('reset',reset)]}))
    source = [Path(__file__).resolve(), ROOT/'scripts/v2_p2_atlas.py', ROOT/'scripts/v2_p2_atlas_dev_one_step.py',
              ROOT/'prism/data.py', *sorted((ROOT/'prism/v2').glob('*.py'))]
    version = dict(head=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
                   source_sha256={str(p.relative_to(ROOT)):digest(p) for p in source},numpy=np.__version__)
    groups = defaultdict(lambda: defaultdict(list))
    for row in distance_rows:
        groups[row['track'],row['arm']][row['system']].append(row)
    distance = {track: {arm: {k:np.mean([np.mean([row[k] for row in block],axis=(0,1))
                        for block in proteins.values()],axis=0).tolist() for k in ('free_crps_nm','reset_crps_nm')}
                        for (t,arm),proteins in groups.items() if t == track} for track in TRACKS[1:]}
    total = perf_counter()-t0
    save('raw', dict(config=c, config_sha256=DIGEST, version=version, coverage=coverage, inputs=inputs,
        mapping=mappings, fits=fits, t11_scores=rows, t01_scores=distance_rows, elapsed_s=total, failures=[]))
    save('summary', dict(validation=summarize(rows), distance_diagnostic=distance, elapsed_s=total,
                         fits=fits, t11_rows=len(rows), t01_rows=len(distance_rows)))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        failure = PREFIX.with_name(PREFIX.name + '_failure.json')
        if not failure.exists():
            save('failure', dict(traceback=traceback.format_exc(), config_sha256=DIGEST))
        raise
