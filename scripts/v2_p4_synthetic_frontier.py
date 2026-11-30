"""Compare joint and sequential spatial/temporal search on held-out simulations."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from prism.v2 import oracle, synthetic
from scripts.v2_p1_task_switch import systems

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/v2/p4'
CONFIG = {
    'seeds': [20261209, 20261210, 20261211], 'bootstrap_seed': 41019,
    'n_train': 32, 'n_validation': 8, 'n_test': 8, 'n_steps': 260,
    'history': [1, 2, 4, 8], 'horizon': 8, 'window_step': 16,
    'budgets': [2, 4, 8, 16], 'cost': 'number of retained scalar history values d * H',
    'fixed': 'one shape (d,H) and mapping per family/budget selected by macro validation CRPS',
    'sequential': 'select mapping at H=1 on validation among feasible subsets, then select its H',
    'joint': 'select subset and H together on validation for each task and budget',
    'scope': 'synthetic search reference, no learned routing',
}


def run(system, seed):
    started = perf_counter()
    n, m, t = (CONFIG[k] for k in ('n_train', 'n_validation', 'n_test'))
    history = CONFIG['history']
    horizon = CONFIG['horizon']
    data = synthetic.dataset_all(system, n_traj=n + m + t, seed=seed, n_steps=CONFIG['n_steps'])
    train, val, test = oracle._split(data, n + m + t, m)
    starts = range(max(history) - 1, CONFIG['n_steps'] - horizon, CONFIG['window_step'])
    windows = [(i, j) for i in range(t) for j in starts]
    configs = [c for c in oracle.candidate_configs(system, history) if c.cost <= max(CONFIG['budgets'])]
    validation = []
    models = []
    for task in system.tasks:
        task_models = [oracle._fit(train['features'], train['targets'][task], c) for c in configs]
        models.append(task_models)
        validation.append([oracle._score(val['features'], val['targets'][task], c, model,
                                         horizon, pairs=windows)['crps']
                           for c, model in zip(configs, task_models, strict=True)])
    validation = np.asarray(validation)
    comparisons = {}
    for budget in CONFIG['budgets']:
        eligible = [i for i, c in enumerate(configs) if c.cost <= budget]
        fixed = min(eligible, key=lambda i: validation[:, i].mean())
        selected = []
        for task_index in range(len(system.tasks)):
            values = validation[task_index]
            first = min((i for i in eligible if configs[i].H == 1), key=values.__getitem__)
            sequential = min((i for i in eligible if configs[i].features == configs[first].features),
                             key=values.__getitem__)
            selected.append({'joint': min(eligible, key=values.__getitem__),
                             'sequential': sequential, 'fixed': fixed})
        # Select the strongest common shape while allowing task-specific mappings at that shape.
        shapes = sorted({(configs[i].dim, configs[i].H) for i in eligible})
        shape_options = []
        for shape in shapes:
            members = [i for i in eligible if (configs[i].dim, configs[i].H) == shape]
            best = [min(members, key=row.__getitem__) for row in validation]
            shape_options.append((np.mean([validation[k, i] for k, i in enumerate(best)]), best))
        _, best_shape = min(shape_options, key=lambda item: item[0])
        comparisons[budget] = {}
        for task_index, task in enumerate(system.tasks):
            target = test['targets'][task]
            choices = dict(selected[task_index], fixed_shape=best_shape[task_index])
            comparisons[budget][task] = {}
            for name, index in choices.items():
                cfg, model = configs[index], models[task_index][index]
                score = oracle._score(test['features'], target, cfg, model, horizon, pairs=windows)
                comparisons[budget][task][name] = dict(index=index, cost=cfg.cost,
                                                       per_window=score['per_window'].tolist())
    return dict(seed=seed, windows=windows, candidates=[c.label(system) for c in configs],
                candidate_costs=[c.cost for c in configs], validation=validation.tolist(),
                comparisons=comparisons, elapsed_s=perf_counter() - started)


def summarize(rows):
    rng = np.random.default_rng(CONFIG['bootstrap_seed'])
    result = {}
    for budget in CONFIG['budgets']:
        scores, costs, per_trajectory = {}, {}, {}
        for arm in ('joint', 'sequential', 'fixed_shape', 'fixed'):
            points, spent = [], []
            for row in rows:
                block = [task[arm] for task in row['comparisons'][budget].values()]
                trajectory_ids = np.array(row['windows'])[:, 0]
                average = np.mean([x['per_window'] for x in block], axis=0)
                points.append([average[trajectory_ids == i].mean() for i in np.unique(trajectory_ids)])
                spent.extend(x['cost'] for x in block)
            per_trajectory[arm] = np.asarray(points)
            scores[arm], costs[arm] = float(np.mean(points)), float(np.mean(spent))
        draws = rng.integers(CONFIG['n_test'], size=(len(rows), 10000, CONFIG['n_test']))
        intervals = {}
        for other in ('sequential', 'fixed_shape', 'fixed'):
            gap = per_trajectory[other] - per_trajectory['joint']
            bootstrap = np.take_along_axis(gap[:, None, :], draws, axis=2).mean(axis=(0, 2))
            intervals[other] = [float(gap.mean()), *np.quantile(bootstrap, [.025, .975]).tolist()]
        result[budget] = dict(crps=scores, actual_cost=costs, paired_gain_joint=intervals)
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    config = OUT / 'synthetic_frontier_config.json'
    raw = OUT / 'synthetic_frontier_raw.json'
    if raw.exists():
        raise FileExistsError(raw)
    payload = json.dumps(CONFIG, indent=2, sort_keys=True) + '\n'
    if config.exists():
        if config.read_text() != payload:
            raise ValueError('frozen configuration differs')
    else:
        config.write_text(payload)
    started = perf_counter()
    experiments = {}
    for family, system in systems().items():
        rows = [run(system, seed) for seed in CONFIG['seeds']]
        summary = summarize(rows)
        experiments[family] = dict(rows=rows, summary=summary)
        print(family, json.dumps(summary[8]), flush=True)
    source = [Path(__file__).resolve(), ROOT / 'scripts/v2_p1_task_switch.py',
              ROOT / 'prism/v2/synthetic.py', ROOT / 'prism/v2/oracle.py']
    record = dict(config=CONFIG, config_sha256=sha256(config.read_bytes()).hexdigest(),
                  head=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                  source_sha256={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in source},
                  elapsed_s=perf_counter() - started, experiments=experiments)
    with raw.open('x') as handle:
        json.dump(record, handle, allow_nan=False, separators=(',', ':'))
    print(raw, sha256(raw.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
