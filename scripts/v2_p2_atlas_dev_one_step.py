"""Development-only T01 diagnostic; run from repo with PYTHONPATH=."""
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter
import tomllib
import traceback

import numpy as np
from v2_p2_atlas import ROOT, OUT, CONFIG_HASH, atlas, crps, dynamics, fit_arrays, programs

TRACKS = {'train': 'train', 'validation_seen': 'train', 'validation_unseen': 'validation'}
PREFIX = OUT / 'atlas_t01_dev_one_step'


def save(suffix, payload):
    path = PREFIX.with_name(PREFIX.name + suffix + '.json')
    with path.open('x') as handle:
        json.dump(payload, handle, allow_nan=False, separators=(',', ':'))
    print(f'{path}: {sha256(path.read_bytes()).hexdigest()}', flush=True)


def reset_predictions(model, series, start, history, horizon, members, seed):
    # A separate diagnostic, never used as input to free generation. The RNG
    # advances exactly as in generate() for the same model/window.
    rng = np.random.default_rng(seed)
    return np.stack([model.step(np.broadcast_to(series[k:k + history],
                    (members, history, series.shape[1])).copy(), rng)
                     for k in range(start, start + horizon)], axis=1)


def summarize(records, stride):
    groups = defaultdict(list)
    for row in records:
        for mode in ('free', 'reset'):
            groups[row['track'], row['arm'], row['system'], mode].append(row[mode + '_crps_nm'])
    proteins = {k: np.mean(rows, axis=0) for k, rows in groups.items()}
    report = {}
    for track in list(TRACKS)[1:]:
        systems = sorted({r['system'] for r in records if r['track'] == track})
        report[track] = {'systems': systems, 'arms': {}}
        for arm in sorted({r['arm'] for r in records}):
            free, reset = (np.stack([proteins[track, arm, s, mode] for s in systems])
                           for mode in ('free', 'reset'))
            delta = free - reset
            entry = {'free_mean_nm': float(free.mean()), 'reset_mean_nm': float(reset.mean()),
                     'paired_gap_nm': float(delta.mean()),
                     'protein_mean_gap_nm': dict(zip(systems, delta.mean(axis=1).tolist())),
                     'lead_means_nm': {str(round((i + 1) * stride, 8)): [float(a[:, i].mean()) for a in (free, reset)]
                                       for i in (0, 9, 24, 49)}}
            if arm != 'persistence':
                pf, pr = (np.stack([proteins[track, 'persistence', s, mode] for s in systems])
                          for mode in ('free', 'reset'))
                entry['excess_vs_matched_persistence_nm'] = [float((free - pf).mean()), float((reset - pr).mean())]
            report[track]['arms'][arm] = entry
    return report


def main():
    started = perf_counter()
    timers = defaultdict(float)
    config_bytes = (OUT / 'atlas_t01_pilot_config.json').read_bytes()
    if sha256(config_bytes).hexdigest() != CONFIG_HASH:
        raise ValueError('Frozen config digest mismatch')
    frozen = json.loads(config_bytes)
    if sha256((ROOT / 'data/splits/global_canonical.json').read_bytes()).hexdigest() != frozen['canonical_split_sha256']:
        raise ValueError('Canonical split digest mismatch')
    c = dict(frozen, systems={fold: frozen['systems'][fold] for fold in set(TRACKS.values())},
             replicas={track: frozen['replicas'][track] for track in TRACKS})
    dataset = tomllib.loads((ROOT / 'configs/local.toml').read_text())['paths']['atlas']
    H, L, S = (c[k] for k in ('history_frames', 'horizon_frames', 'rollout_samples'))
    structures, mapping, fit_counts, records, input_log = {}, {}, {}, [], []
    for track, fold in TRACKS.items():
        for row in c['systems'][fold]:
            system = row['system']
            for rep in c['replicas'][track]:
                t0 = perf_counter()
                try:
                    replica, = atlas.discover(dataset, [system], (rep,))
                    stride = round(c['stride_ns'] / replica.dt_ns)
                    if not np.isclose(stride * replica.dt_ns, c['stride_ns'], atol=1e-8, rtol=0):
                        raise ValueError('native stride does not divide pilot grid')
                    frames = np.arange(0, replica.n_frames, stride)
                    structures[track, system, rep] = atlas.build_structure(replica, frames)
                    input_log.append(dict(track=track, system=system, replica=rep, frames=len(frames), native_dt_ns=replica.dt_ns))
                except Exception as exc:
                    raise RuntimeError(f'input: {track}, {system}, R{rep}') from exc
                timers['input_s'] += perf_counter() - t0
    print(f'Loaded {len(structures)} allowed replicas ({timers["input_s"]:.2f}s)', flush=True)
    for seed in c['seeds']:
        t0 = perf_counter()
        projected = {}
        for case, st in structures.items():
            ca = st.residue_index[st.atom_name == 'CA']
            spec, columns, meta = programs(ca, c['target_pair_fractions'], seed)
            mapping[f'{seed}:{case[1]}'] = meta
            values = spec.project(st)
            projected[case] = {key: values[:, ix] for key, ix in columns.items()}
        timers['projection_s'] += perf_counter() - t0
        training = [k for k in projected if k[0] == 'train']
        for key in next(iter(projected.values())):
            arm, target = key
            t0 = perf_counter()
            x, y = fit_arrays([projected[k][key] for k in training], H, c['training_window_step_frames'])
            model = dynamics.TokenDynamics.fit(x, y, ridge=c['ridge'])
            timers['fit_s'] += perf_counter() - t0
            fit_counts[f'{seed}:{arm}:{target}'] = len(x)
            for (track, system, rep), data in projected.items():
                if track == 'train':
                    continue
                series = data[key]
                for j in range(0, len(series) - H - L + 1, c['evaluation_window_step_frames']):
                    pair_seed = np.random.SeedSequence([seed, rep, j])
                    t0 = perf_counter()
                    free = dynamics.generate(model, series[j:j + H].copy(), L, S, seed=pair_seed)
                    timers['free_s'] += perf_counter() - t0
                    t0 = perf_counter()
                    reset = reset_predictions(model, series, j, H, L, S, pair_seed)
                    timers['reset_s'] += perf_counter() - t0
                    t0 = perf_counter()
                    if not (np.isfinite(free).all() and np.isfinite(reset).all()
                            and np.array_equal(free[:, 0], reset[:, 0])):
                        raise ValueError(f'invalid paired samples: {track}, {system}, R{rep}, {seed}, {key}, {j}')
                    for q, col in ([(0, 0), (1, 1)] if target == -1 else [(target, 0)]):
                        target_series = data['target_only_var', q][:, 0]
                        truth = target_series[j + H:j + H + L]
                        row = dict(seed=seed, track=track, system=system, replica=rep, target=q, initial_end_frame=j + H - 1)
                        records.append(dict(row, arm=arm, free_crps_nm=crps(free[:, :, col], truth).tolist(),
                                            reset_crps_nm=crps(reset[:, :, col], truth).tolist(),
                                            free_negative_fraction=float((free[:, :, col] < 0).mean()),
                                            reset_negative_fraction=float((reset[:, :, col] < 0).mean())))
                        if arm == 'target_only_var':
                            records.append(dict(row, arm='persistence',
                                free_crps_nm=np.abs(truth - target_series[j + H - 1]).tolist(),
                                reset_crps_nm=np.abs(truth - target_series[j + H - 1:j + H + L - 1]).tolist()))
                    timers['checks_and_scoring_s'] += perf_counter() - t0
        print(f'Seed {seed}: {len(records)} cumulative paired rows', flush=True)
    source = [Path(__file__).resolve(), ROOT / 'scripts/v2_p2_atlas.py', ROOT / 'prism/data.py',
              *sorted((ROOT / 'prism/v2').glob('*.py'))]
    git = ['git', '-C', str(ROOT)]
    version = dict(head=subprocess.check_output(git + ['rev-parse', 'HEAD'], text=True).strip(),
                   source_sha256={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in source},
                   python=platform.python_version(), numpy=np.__version__,
                   threads={key: os.environ.get(key) for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')})
    protocol = {'free': 'initial H only; unchanged pilot generation',
                'reset': 'one-step forecasts from H ground-truth frames ending before each scored frame; no coherent path',
                'cost': 'same S, L transition calls and fitted model; reset consumes L-1 extra observed frames; not budget-matched in observations',
                'aggregation': 'mean over windows, targets and seeds within each protein; equal proteins within each validation track',
                'limits': 'development only; descriptive gap conflates refreshed observations and removal of generated-history error; no statistical inference or tuning',
                'lead_ns': [round((i + 1) * c['stride_ns'], 8) for i in range(L)]}
    keys = [(r['track'], r['system'], r['replica'], r['seed'], r['target'], r['initial_end_frame'], r['arm']) for r in records]
    if len(set(keys)) != len(keys) or set(r[0] for r in keys) != set(TRACKS) - {'train'}:
        raise ValueError('invalid score keys')
    for row in records:
        if len(row['free_crps_nm']) != L or len(row['reset_crps_nm']) != L or row['free_crps_nm'][0] != row['reset_crps_nm'][0]:
            raise ValueError('invalid paired scores')
    report = summarize(records, c['stride_ns'])
    timers['total_before_write_s'] = perf_counter() - started
    save('_raw', dict(config_sha256=CONFIG_HASH, config=c, protocol=protocol, version=version,
                      inputs=input_log, mapping=mapping, fit_window_counts=fit_counts,
                      timings_s=dict(timers), failures=[], scores=records))
    save('_summary', dict(protocol=protocol, timings_s=dict(timers), paired_rows=len(records), validation=report))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        save('_failure', {'traceback': traceback.format_exc()})
        raise
