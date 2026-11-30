"""Budget-matched synthetic task-swap follow-up, with held-out trajectories."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from prism.v2 import oracle, synthetic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/v2/p1'
CONFIG = {
    'seeds': [20261130, 20261201, 20261202], 'bootstrap_seed': 31019,
    'fold_sizes': [48, 8, 8], 'n_steps': 260, 'dimension': 1, 'H': 4, 'L': 8,
    'window_step': 12, 'families': ['ou_modes', 'oscillator', 'xor_gate'],
    'selection': 'per-task minimum validation mean path CRPS, tie by feature order',
    'contrast': 'off-diagonal mean minus diagonal, averaged equally across tasks',
    'bootstrap_draws': 10000, 'bootstrap_unit': 'test trajectory stratified by simulation seed',
    'scope': 'canonical basis, fixed budget; extensions add fast_position and input_a targets',
}


def oscillator_tasks(rng, steps):
    x, targets = synthetic.coupled_oscillator(rng, steps)
    return x, dict(targets, fast_position=x[:, 1])


def xor_tasks(rng, steps):
    x, targets = synthetic.xor_gate(rng, steps)
    return x, dict(targets, input_a=x[:, 0])


def systems():
    return {
        'ou_modes': synthetic.SYSTEMS['ou_modes'],
        'oscillator': replace(synthetic.SYSTEMS['oscillator'], simulate=oscillator_tasks,
                              tasks=('slow_position', 'fast_position')),
        'xor_gate': replace(synthetic.SYSTEMS['xor_gate'], simulate=xor_tasks,
                            tasks=('signed_product', 'input_a')),
    }


def pairs(data):
    features = data['features']
    return [(t, s) for t in range(len(features))
            for s in range(CONFIG['H'] - 1, features.shape[1] - CONFIG['L'], CONFIG['window_step'])]


def run(system, seed):
    train, val, test = oracle._split(synthetic.dataset_all(
        system, n_traj=sum(CONFIG['fold_sizes']), n_steps=CONFIG['n_steps'], seed=seed),
        sum(CONFIG['fold_sizes']), CONFIG['fold_sizes'][2])
    val_pairs, test_pairs = pairs(val), pairs(test)
    configs = [oracle.Config((i,), CONFIG['H']) for i in range(len(system.candidates))]
    models, selection, validation = {}, {}, {}
    for task in system.tasks:
        models[task] = [oracle._fit(train['features'], train['targets'][task], cfg) for cfg in configs]
        validation[task] = [oracle._score(val['features'], val['targets'][task], cfg, model, CONFIG['L'],
                                          pairs=val_pairs)['crps']
                            for cfg, model in zip(configs, models[task], strict=True)]
        selection[task] = int(np.argmin(validation[task]))
    matrix = {}
    tids = np.asarray([t for t, _ in test_pairs])
    for task in system.tasks:
        matrix[task] = {}
        for source, index in selection.items():
            score = oracle._score(test['features'], test['targets'][task], configs[index],
                                  models[task][index], CONFIG['L'], pairs=test_pairs)
            assert np.array_equal(score['tids'], tids)
            matrix[task][source] = score['per_window'].tolist()
    return dict(seed=seed, selection={t: configs[i].label(system) for t, i in selection.items()},
                validation={t: dict(zip([c.label(system) for c in configs], v, strict=True))
                            for t, v in validation.items()}, test_windows=test_pairs, scores=matrix)


def summarize(rows):
    tasks = list(rows[0]['scores'])
    rng = np.random.default_rng(CONFIG['bootstrap_seed'])
    gains, matrices = [], []
    for row in rows:
        tids = np.asarray(row['test_windows'])[:, 0]
        cube = np.asarray([[row['scores'][t][source] for source in tasks] for t in tasks])
        matrices.append(cube.mean(axis=-1))
        diagonal = np.diagonal(cube, axis1=0, axis2=1).T
        per_task = (cube.sum(axis=1) - diagonal) / (len(tasks) - 1) - diagonal
        gains.append(np.stack([per_task[:, tids == i].mean(axis=1) for i in np.unique(tids)], axis=1))
    by_seed = np.stack(gains)
    macro = by_seed.mean(axis=1)
    draws = rng.integers(macro.shape[1], size=(len(rows), CONFIG['bootstrap_draws'], macro.shape[1]))
    bootstrap = np.take_along_axis(macro[:, None, :], draws, axis=2).mean(axis=(0, 2))
    interval = np.quantile(bootstrap, [.025, .975])
    return dict(tasks=tasks, cross_task_crps=np.mean(matrices, axis=0).tolist(),
                task_gains=by_seed.mean(axis=(0, 2)).tolist(), seed_gains=macro.mean(axis=1).tolist(),
                macro_gain=float(macro.mean()), paired_ci=interval.tolist(), passes=bool(interval[0] > 0))


def main():
    started = perf_counter()
    payload = json.dumps(CONFIG, indent=2, sort_keys=True) + '\n'
    config = OUT / 'task_switch_config.json'
    if config.exists():
        if config.read_text() != payload:
            raise ValueError('frozen configuration changed')
    else:
        with config.open('x') as handle:
            handle.write(payload)
    path = OUT / 'task_switch_raw.json'
    if path.exists():
        raise FileExistsError(path)
    experiments = {}
    for name, system in systems().items():
        runs = [run(system, seed) for seed in CONFIG['seeds']]
        summary = summarize(runs)
        experiments[name] = {'runs': runs, 'summary': summary}
        print(name, json.dumps(summary), flush=True)
    files = [Path(__file__).resolve(), ROOT / 'prism/v2/oracle.py', ROOT / 'prism/v2/synthetic.py']
    git = ['git', '-C', str(ROOT)]
    result = dict(config=CONFIG, config_sha256=sha256(config.read_bytes()).hexdigest(),
                  elapsed_s=perf_counter() - started, experiments=experiments,
                  head=subprocess.check_output(git + ['rev-parse', 'HEAD'], text=True).strip(),
                  dirty_paths=subprocess.check_output(git + ['status', '--short'], text=True).splitlines(),
                  source_sha256={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in files})
    with path.open('x') as handle:
        json.dump(result, handle, allow_nan=False, separators=(',', ':'))
    print(path, sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
