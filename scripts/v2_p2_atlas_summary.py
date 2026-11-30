"""Summarize frozen pilot scores with paired protein-cluster bootstrap."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def summarize(raw):
    cells = defaultdict(list)
    for r in raw['scores']:
        cells[r['track'], r['arm'], r['system'], r['target']].append(r['crps_nm'])
    rng = np.random.default_rng(20261127)
    result = {}
    for track in sorted({k[0] for k in cells}):
        systems = sorted({k[2] for k in cells if k[0] == track})
        arms = sorted({k[1] for k in cells if k[0] == track})
        draws = rng.integers(len(systems), size=(10000, len(systems)))
        views = {}
        for name, targets in [('task_0', [0]), ('task_1', [1]), ('macro', [0, 1])]:
            estimates = {a: np.array([np.mean([np.mean(cells[track, a, s, t]) for t in targets])
                                      for s in systems]) for a in arms}
            diffs = {}
            for baseline, candidate in [('persistence', a) for a in arms if a != 'persistence'] + [
                    ('target_only_var', a) for a in arms if a not in {'persistence', 'target_only_var'}] + [
                    ('random_single', 'fixed_single'), ('random_shared', 'fixed_shared')]:
                delta = estimates[baseline] - estimates[candidate]
                low, high = np.quantile(delta[draws].mean(axis=1), [.025, .975])
                diffs[baseline + '_minus_' + candidate] = [float(delta.mean()), float(low), float(high)]
            views[name] = {'crps_nm': {a: float(v.mean()) for a, v in estimates.items()},
                           'paired_gain_nm_mean_low_high': diffs}
        probes = defaultdict(list)
        for r in raw['closure_probes']:
            if r['track'] == track:
                probes[r['arm'], r['system']].append(r['gap'])
        result[track] = {'proteins': systems, 'scores': views,
                         'closure_gap_mean': {a: float(np.mean([np.mean(probes[a, s]) for s in systems]))
                                              for a in sorted({p[0] for p in probes})}}
    return result


if __name__ == '__main__':
    folder = Path(__file__).resolve().parents[1] / 'results/v2/p2'
    raw_bytes = (folder / 'atlas_t01_pilot_raw.json').read_bytes()
    result = {'raw_sha256': sha256(raw_bytes).hexdigest(),
              'bootstrap_seed': 20261127, 'bootstrap_draws': 10000,
              'protocols': summarize(json.loads(raw_bytes))}
    with (folder / 'atlas_t01_pilot_summary.json').open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    for k, v in result['protocols'].items():
        print(k, v['scores']['macro'], v['closure_gap_mean'])
