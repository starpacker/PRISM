"""P3 first increment: learn a fixed-library utility table from search traces."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from prism.v2 import oracle, synthetic
from scripts.v2_p1_task_switch import systems

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/v2/p3'
CONFIG = {
    'trace_seeds': [20261203, 20261204, 20261205],
    'evaluation_seeds': [20261206, 20261207, 20261208],
    'train_trajectories': 32, 'score_trajectories': 8, 'steps': 260,
    'dimension': 1, 'history': 4, 'horizon': 8, 'window_step': 12,
    'policy': 'least-squares task ID × candidate utility table; choose lowest predicted CRPS',
    'controls': ['task_blind', 'task_shuffle', 'validation_oracle', 'persistence'],
    'scope': 'seen synthetic families and task IDs, independent rollout trajectories',
}


def score_grid(system, seed, with_test=False):
    n, m = CONFIG['train_trajectories'], CONFIG['score_trajectories']
    data = synthetic.dataset_all(system, seed=seed, n_steps=CONFIG['steps'],
                                 n_traj=n + m * (1 + with_test))
    features = data['features']
    history, horizon = CONFIG['history'], CONFIG['horizon']
    pairs = [(t, j) for t in range(m) for j in range(history - 1, CONFIG['steps'] - horizon,
                                                     CONFIG['window_step'])]
    validation, test, persistence = [], [], []
    for task in system.tasks:
        target = data['targets'][task]
        val_task, test_task = [], []
        for index in range(len(system.candidates)):
            cfg = oracle.Config((index,), history)
            model = oracle._fit(features[:n], target[:n], cfg)
            score = oracle._score(features[n:n + m], target[n:n + m], cfg, model, horizon, pairs=pairs)
            val_task.append(score['crps'])
            if with_test:
                score = oracle._score(features[n + m:], target[n + m:], cfg, model, horizon, pairs=pairs)
                test_task.append(score['per_window'].tolist())
        validation.append(val_task)
        if with_test:
            test.append(test_task)
            persistence.append(np.abs(score['truth'] - score['start'][:, None]).mean(axis=1).tolist())
    return validation, test, persistence, pairs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prefix = OUT / 'synthetic_fixed_library'
    config_path = prefix.with_suffix('.config.json')
    raw_path = prefix.with_suffix('.raw.json')
    payload = json.dumps(CONFIG, sort_keys=True, indent=2) + '\n'
    if raw_path.exists():
        raise FileExistsError(raw_path)
    if config_path.exists():
        if config_path.read_text() != payload:
            raise ValueError('frozen configuration differs')
    else:
        with config_path.open('x') as handle:
            handle.write(payload)
    started = perf_counter()
    result = {}
    for name, system in systems().items():
        trace_start = perf_counter()
        traces = [score_grid(system, seed)[0] for seed in CONFIG['trace_seeds']]
        trace_seconds = perf_counter() - trace_start
        fit_start = perf_counter()
        utility = np.mean(traces, axis=0)
        selected = np.argmin(utility, axis=1)
        blind = np.repeat(np.argmin(utility.mean(axis=0)), len(system.tasks))
        fit_seconds = perf_counter() - fit_start
        runs = []
        means = []
        for seed in CONFIG['evaluation_seeds']:
            validation, test, persistence, pairs = score_grid(system, seed, with_test=True)
            oracle_index = np.argmin(validation, axis=1)
            test = np.asarray(test)
            task_index = np.arange(len(system.tasks))
            own = test[task_index, selected]
            swapped = np.stack([test[t, np.delete(selected, t)].mean(axis=0) for t in task_index])
            arms = dict(proposer=own, task_blind=test[task_index, blind], task_shuffle=swapped,
                        validation_oracle=test[task_index, oracle_index], persistence=np.asarray(persistence))
            means.append({k: float(v.mean()) for k, v in arms.items()})
            runs.append(dict(seed=seed, validation=validation, validation_oracle=oracle_index.tolist(),
                             windows=pairs, test_candidate_scores=test.tolist(), persistence=persistence))
        summary = {k: float(np.mean([row[k] for row in means])) for k in means[0]}
        denominator = summary['persistence'] - summary['validation_oracle']
        regret = ((summary['proposer'] - summary['validation_oracle']) / denominator
                  if denominator > 0 else None)
        result[name] = dict(tasks=system.tasks, candidates=system.candidates, traces=traces,
                            selected=selected.tolist(), blind=blind.tolist(), runs=runs, summary=summary,
                            normalized_regret=regret, trace_seconds=trace_seconds, fit_seconds=fit_seconds)
        print(name, summary, 'regret', regret, flush=True)
    sources = [Path(__file__).resolve(), ROOT / 'scripts/v2_p1_task_switch.py',
               ROOT / 'prism/v2/oracle.py', ROOT / 'prism/v2/synthetic.py']
    record = dict(config=CONFIG, config_sha256=sha256(config_path.read_bytes()).hexdigest(),
                  head=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                  source_sha256={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in sources},
                  elapsed_seconds=perf_counter() - started, experiments=result)
    with raw_path.open('x') as handle:
        json.dump(record, handle, allow_nan=False, separators=(',', ':'))
    print(raw_path, sha256(raw_path.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
