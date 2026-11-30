"""Remaining paired contrasts and per-protein optima for the pointer pilot (read-only)."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

ROOT = Path('/liuyutian/PRISM')
DEST = ROOT/'results/v2/p3'
STEM = 'mdcath_pointer_dev'
SEED = 20261131


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def main():
    raw_path, att_path = DEST/f'{STEM}_raw.json', DEST/f'{STEM}_attribution.json'
    raw, att = json.loads(raw_path.read_bytes()), json.loads(att_path.read_bytes())
    lib = json.loads((DEST/f'{STEM}_config.json').read_bytes())['library']
    labels = ['+'.join(map(str, s)) if s else 'none' for s in lib]
    rows, choices = raw['evaluation'], raw['choices']
    arms = list(choices)
    proteins = list(dict.fromkeys(r['system'] for r in rows))
    scores = {a: np.array([r['scores'][i] for r, i in zip(rows, choices[a], strict=True)]) for a in arms}
    by_prot = {a: np.array([scores[a][[r['system'] == p for r in rows]].mean() for p in proteins]) for a in arms}
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(proteins), size=(10000, len(proteins)))
    boot = {a: by_prot[a][draws].mean(axis=1) for a in arms}
    pairs = [('train_fixed', 'target_only'), ('greedy_map', 'target_only'), ('utility_argmin', 'target_only'),
             ('zero_history', 'target_only'), ('task_swap', 'train_fixed'), ('beam_map', 'zero_history')]
    out = dict(source_sha256=digest(raw_path), attribution_sha256=digest(att_path),
               analysis_source_sha256=digest(Path(__file__).resolve()), seed=SEED, paired={},
               choice_counts={a: {labels[i]: int(sum(1 for j in choices[a] if j == i))
                                  for i in range(len(lib)) if any(j == i for j in choices[a])} for a in arms},
               per_protein={}, eval_best_pair_vs_target={})
    for a, b in pairs:
        d = boot[a]-boot[b]
        out['paired'][f'{a}-{b}'] = dict(mean=float(by_prot[a].mean()-by_prot[b].mean()),
                                         lo=float(np.quantile(d, .025)), hi=float(np.quantile(d, .975)),
                                         prob_improves=float(np.mean(d < 0)))
    for q in (0, 1):
        out['per_protein'][str(q)] = {}
        for p in proteins:
            sel = [r for r in rows if r['system'] == p and r['task'] == q]
            m = np.array([r['scores'] for r in sel]).mean(axis=0)
            out['per_protein'][str(q)][p] = dict(argmin=labels[int(m.argmin())],
                                                target_minus_best=float(m[0]-m.min()),
                                                best=float(m.min()), target=float(m[0]))
        ev = np.array([r['scores'] for r in rows if r['task'] == q])
        pair_only = [i for i, s in enumerate(lib) if len(s) == 2 and (0 in s or True)]
        del pair_only
        out['eval_best_pair_vs_target'][str(q)] = dict(
            best_pair_minus_target=float(ev[:, [i for i, s in enumerate(lib) if len(s) == 2]].mean(axis=0).min()-ev[:, 0].mean()),
            n_proteins_pair_helps=int(sum(v['target_minus_best'] > 0 and '+' in v['argmin']
                                          for v in out['per_protein'][str(q)].values())),
            n_proteins=int(len(proteins)))
    with (DEST/f'{STEM}_contrasts.json').open('x') as f:
        json.dump(out, f, allow_nan=False, indent=1)
    print(json.dumps(out['paired'], indent=1))
    print(json.dumps(out['choice_counts'], indent=1))
    print(json.dumps(out['eval_best_pair_vs_target'], indent=1))
    for q in (0, 1):
        print('task', q, {p: (v['argmin'], round(v['target_minus_best'], 4))
                          for p, v in out['per_protein'][str(q)].items()})
    print('contrasts', digest(DEST/f'{STEM}_contrasts.json'))


if __name__ == '__main__':
    main()
