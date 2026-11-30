"""Protein-paired uncertainty for the bounded mdCATH pointer pilot (read-only)."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

ROOT = Path('/liuyutian/PRISM')
DEST = ROOT/'results/v2/p3'
STEM = 'mdcath_pointer_dev'
SEED = 20261130
ARMS = ['target_only', 'train_fixed', 'greedy_map', 'beam_map', 'utility_argmin',
        'task_swap', 'zero_history', 'per_window_oracle']


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def main():
    src = DEST/f'{STEM}_raw.json'
    raw = json.loads(src.read_bytes())
    rows, choices = raw['evaluation'], raw['choices']
    proteins = list(dict.fromkeys(r['system'] for r in rows))
    scores = {arm: np.array([r['scores'][i] for r, i in zip(rows, choices[arm], strict=True)]) for arm in ARMS}
    by_protein = {arm: np.array([scores[arm][[r['system'] == p for r in rows]].mean() for p in proteins])
                  for arm in ARMS}
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(proteins), size=(10000, len(proteins)))
    boot = {arm: by_protein[arm][draws].mean(axis=1) for arm in ARMS}
    pairs = [('beam_map', 'target_only'), ('beam_map', 'train_fixed'), ('greedy_map', 'beam_map'),
             ('beam_map', 'task_swap'), ('task_swap', 'target_only'), ('beam_map', 'utility_argmin')]
    paired = {}
    for a, b in pairs:
        d = boot[a]-boot[b]
        paired[f'{a}-{b}'] = dict(mean=float(by_protein[a].mean()-by_protein[b].mean()),
                                  lo=float(np.quantile(d, .025)), hi=float(np.quantile(d, .975)),
                                  prob_improves=float(np.mean(d < 0)))
    lib = raw['config_sha256'] and json.loads((DEST/f'{STEM}_config.json').read_bytes())['library']
    counts = {arm: {str(s): int(sum(1 for i in choices[arm] if lib[i] == s)) for s in lib}
              for arm in ('beam_map', 'greedy_map', 'train_fixed')}
    task_counts = {arm: {str(q): {str(s): int(sum(1 for i, r in zip(choices[arm], rows, strict=True)
                                              if r['task'] == q and lib[i] == s)) for s in lib}
                         for q in (0, 1)} for arm in ('beam_map',)}
    out = dict(source_sha256=digest(src), analysis_source_sha256=digest(Path(__file__).resolve()),
               seed=SEED, resamples=10000, proteins=proteins, windows=len(rows),
               windows_by_task={str(q): int(sum(1 for r in rows if r['task'] == q)) for q in (0, 1)},
               protein_crps={arm: by_protein[arm].tolist() for arm in ARMS},
               overall_crps={arm: float(scores[arm].mean()) for arm in ARMS},
               paired_cluster_bootstrap=paired, library=lib, choice_counts=counts,
               choice_counts_by_task=task_counts,
               losses=[raw['losses'][0], raw['losses'][len(raw['losses'])//2], raw['losses'][-1]],
               agree_with_train_fixed={arm: float(np.mean([i == j for i, j in
                   zip(choices[arm], choices['train_fixed'], strict=True)])) for arm in ARMS})
    with (DEST/f'{STEM}_analysis.json').open('x') as f:
        json.dump(out, f, allow_nan=False, indent=1)
    print(json.dumps(dict(overall_crps=out['overall_crps'], paired=paired,
                          agree=out['agree_with_train_fixed']), indent=1))
    print('library', lib)
    print('beam counts', counts['beam_map'])
    print('beam counts by task', task_counts['beam_map'])
    print('loss', out['losses'])
    print('analysis', digest(DEST/f'{STEM}_analysis.json'))


if __name__ == '__main__':
    main()
