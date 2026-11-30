"""Frozen, CPU-only ATLAS T01 pilot; writes raw paired window scores."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib

import numpy as np

from prism.v2 import atlas, dynamics
from prism.v2.operators import compile_mapping

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/v2/p2'
CONFIG_HASH = '228575234c6ba05634082515a47d7b06a3ca2c95401a9a8ca5bf65d574c801b2'


def programs(residues, fractions, seed):
    n = len(residues)
    targets = [tuple((n - 1) * a // b for a, b in pair) for pair in fractions]
    fixed = [[(i, i + 2), (j - 2, j)] for i, j in targets]
    if len(set(targets + sum(fixed, []))) != 6:
        raise ValueError('target or contextual pairs overlap')
    allowed = sorted(set((i, i + 2) for i in range(n - 2)) - set(targets + sum(fixed, [])))
    rng = np.random.default_rng(seed)
    random = [[allowed[k] for k in row] for row in rng.choice(len(allowed), (2, 2), replace=False)]
    by_arm = {('target_only_var', i): [target] for i, target in enumerate(targets)}
    for name, context in [('fixed', fixed), ('random', random)]:
        by_arm.update({(name + '_single', i): [target, *context[i]] for i, target in enumerate(targets)})
        by_arm[(name + '_shared', -1)] = targets + sum(context, [])
    pairs = sorted(set(p for arm in by_arm.values() for p in arm))

    def point(i):
        return {'op': 'center', 'select': {'residues': [int(residues[i])], 'name': 'CA'}}

    def mapping(keys):
        return compile_mapping({'variables': [{'id': f'p{i}_{j}', 'node': {
            'op': 'distance', 'a': point(i), 'b': point(j), 'quantize': -1}}
            for i, j in keys]})

    spec = mapping(pairs)
    columns = {k: [pairs.index(p) for p in v] for k, v in by_arm.items()}
    meta = {f'{a}:{t}': {'pairs_in_ca_order': ps, 'program_hash': mapping(ps).hash,
                         'support_bits': mapping(ps).support_bits, 'd': len(ps)}
            for (a, t), ps in by_arm.items()}
    return spec, columns, meta


def crps(paths, truth):
    """CRPS of the empirical ensemble (member axis first), by future step."""
    samples = len(paths)
    weights = 2 * np.arange(samples) - samples + 1
    return (np.abs(paths - truth).mean(axis=0)
            - np.einsum('i,ij->j', weights, np.sort(paths, axis=0)) / samples**2)


def fit_arrays(series, H, step=1):
    windows = [dynamics.make_windows(x, H) for x in series]
    return tuple(np.concatenate([w[i][::step] for w in windows]) for i in range(2))


def main():
    started = perf_counter()
    config_bytes = (OUT / 'atlas_t01_pilot_config.json').read_bytes()
    assert sha256(config_bytes).hexdigest() == CONFIG_HASH
    c = json.loads(config_bytes)
    assert sha256((ROOT / 'data/splits/global_canonical.json').read_bytes()).hexdigest() == c['canonical_split_sha256']
    dataset = tomllib.loads((ROOT / 'configs/local.toml').read_text())['paths']['atlas']
    H, L, S = (c[k] for k in ('history_frames', 'horizon_frames', 'rollout_samples'))
    tracks = {'train': 'train', 'validation_seen': 'train', 'validation_unseen': 'validation',
              'test_seen': 'train', 'test_unseen': 'test'}
    structures, failures, mapping_info, timings = {}, [], {}, defaultdict(float)
    for track, fold in tracks.items():
        for row in c['systems'][fold]:
            system = row['system']
            for rep in c['replicas'][track]:
                t0 = perf_counter()
                try:
                    replica, = atlas.discover(dataset, [system], (rep,))
                    stride = round(c['stride_ns'] / replica.dt_ns)
                    if not np.isclose(stride * replica.dt_ns, c['stride_ns'], atol=1e-8, rtol=0):
                        raise ValueError('native stride does not divide pilot grid')
                    structures[(track, system, rep)] = atlas.build_structure(
                        replica, np.arange(0, replica.n_frames, stride))
                except Exception as exc:
                    failures.append(dict(track=track, system=system, replica=rep, error=repr(exc)))
                timings['input_s'] += perf_counter() - t0
    if failures:
        with (OUT / 'atlas_t01_pilot_failures.json').open('x') as handle:
            json.dump(failures, handle, indent=2)
        raise RuntimeError(f'{len(failures)} frozen input failures; no replacement or results')
    print(f'Loaded {len(structures)} replicas in {timings["input_s"]:.1f} s', flush=True)
    records, probes, counts = [], [], {}
    for seed in c['seeds']:
        t0 = perf_counter()
        projected, rg = {}, {}
        rg_map = compile_mapping({'variables': [{'id': 'rg', 'node': {'op': 'gyration'}}]})
        for key, structure in structures.items():
            _, system, _ = key
            ca = structure.residue_index[structure.atom_name == 'CA']
            spec, columns, meta = programs(ca, c['target_pair_fractions'], seed)
            mapping_info[f'{seed}:{system}'] = meta
            values = spec.project(structure)
            rg[key] = rg_map.project(structure)
            projected[key] = {arm: values[:, ix] for arm, ix in columns.items()}
        timings['projection_s'] += perf_counter() - t0
        train = [key for key in projected if key[0] == 'train']
        for arm, target in next(iter(projected.values())):
            key = arm, target
            t0 = perf_counter()
            x, y = fit_arrays([projected[k][key] for k in train], H, c['training_window_step_frames'])
            model = dynamics.TokenDynamics.fit(x, y, ridge=c['ridge'])
            timings['fit_s'] += perf_counter() - t0
            counts[f'{seed}:{arm}:{target}'] = len(x)
            for case, data in projected.items():
                track, system, rep = case
                if track == 'train':
                    continue
                series = data[key]
                starts = range(0, len(series) - H - L + 1, c['evaluation_window_step_frames'])
                for j in starts:
                    t0 = perf_counter()
                    paths = dynamics.generate(model, series[j:j + H].copy(), L, S,
                                              seed=np.random.SeedSequence([seed, rep, j]))
                    timings['rollout_s'] += perf_counter() - t0
                    if not np.isfinite(paths).all():
                        raise ValueError(f'nonfinite rollout: {case}, {key}, start={j}')
                    for q, col in ([(0, 0), (1, 1)] if target == -1 else [(target, 0)]):
                        truth = data[('target_only_var', q)][j + H:j + H + L, 0]
                        row = dict(seed=seed, track=track, system=system, replica=rep, target=q,
                                   initial_end_frame=j + H - 1)
                        records.append(dict(row, arm=arm, crps_nm=float(crps(paths[:, :, col], truth).mean()),
                                            negative_fraction=float((paths[:, :, col] < 0).mean())))
                        if arm == 'target_only_var':
                            last = float(series[j + H - 1, 0])
                            records.append(dict(row, arm='persistence', crps_nm=float(np.abs(truth - last).mean()),
                                                negative_fraction=0.0))
            if arm == 'target_only_var':
                continue
            t0 = perf_counter()

            def extra(k):
                if target == -1:
                    return rg[k]
                return np.column_stack([rg[k], projected[k][('target_only_var', 1 - target)]])

            e, _ = fit_arrays([extra(k) for k in train], H)
            for case in projected:
                track, system, rep = case
                if track == 'train':
                    continue
                tx, ty = fit_arrays([projected[case][key]], H, c['evaluation_window_step_frames'])
                te, _ = fit_arrays([extra(case)], H, c['evaluation_window_step_frames'])
                scores = dynamics.closure_probe(x, e, y, evaluation=(tx, te, ty), ridge=c['ridge'])
                probes.append(dict(seed=seed, track=track, system=system, replica=rep, arm=arm, target=target, **scores))
            timings['probe_s'] += perf_counter() - t0
        print(f'Completed seed {seed}: {len(records)} cumulative scores', flush=True)
    source = [Path(__file__), ROOT / 'prism/data.py', *sorted((ROOT / 'prism/v2').glob('*.py'))]
    git = ['git', '-C', str(ROOT)]
    result = dict(config_sha256=CONFIG_HASH, config=c, failures=failures, mapping=mapping_info,
                  fit_window_counts=counts, timings_s=dict(timings, total=perf_counter() - started),
                  version=dict(head=subprocess.check_output(git + ['rev-parse', 'HEAD'], text=True).strip(),
                               dirty_paths=subprocess.check_output(git + ['status', '--porcelain'], text=True).splitlines(),
                               source_sha256={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in source}),
                  scores=records, closure_probes=probes)
    path = OUT / 'atlas_t01_pilot_raw.json'
    with path.open('x') as handle:
        json.dump(result, handle, allow_nan=False, separators=(',', ':'))
    print(f'{path}: {sha256(path.read_bytes()).hexdigest()}', flush=True)


if __name__ == '__main__':
    main()
