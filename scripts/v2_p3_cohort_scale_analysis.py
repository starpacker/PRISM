"""Class-level and oracle contrasts for the cohort-scale study (read-only)."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

DEST = Path('/liuyutian/PRISM/results/v2/p3')
STEM = 'mdcath_cohort_scale'
SEED = 20261202


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def ranks(x):
    return np.argsort(np.argsort(x))


def analyse_split(rows, q, classes, rng, resamples=10000):
    sub = [r for r in rows if r['task'] == q]
    prot = sorted({r['system'] for r in sub})
    mat = np.array([r['scores'] for r in sub])
    idx = np.array([prot.index(r['system']) for r in sub])
    per_protein = np.array([mat[idx == i].mean(axis=0) for i in range(len(prot))])
    class_mean = {k: float(mat[:, cols].mean()) for k, cols in classes.items()}
    draws = rng.integers(0, len(prot), size=(resamples, len(prot)))
    boot = {k: per_protein[:, cols].mean(axis=1)[draws].mean(axis=1) for k, cols in classes.items()}
    target = per_protein[:, 0]
    best_pair = per_protein[:, classes['pairs']].min(axis=1)
    best_any = per_protein.min(axis=1)
    gap = target-best_any
    gap_boot = (target-best_any)[draws].mean(axis=1)
    pair_gap = (target-best_pair)[draws].mean(axis=1)
    return dict(
        windows=len(sub), proteins=len(prot), class_crps=class_mean,
        class_bootstrap={k: dict(mean=float(boot[k].mean()), lo=float(np.quantile(boot[k], .025)),
                                 hi=float(np.quantile(boot[k], .975))) for k in boot},
        pairs_minus_target=dict(mean=float(per_protein[:, classes['pairs']].mean()-target.mean()),
                                lo=float(np.quantile((per_protein[:, classes['pairs']].mean(axis=1) -
                                                      target)[draws].mean(axis=1), .025)),
                                hi=float(np.quantile((per_protein[:, classes['pairs']].mean(axis=1) -
                                                      target)[draws].mean(axis=1), .975)),
                                prob_pairs_better=float(np.mean(
                                    per_protein[:, classes['pairs']].mean(axis=1)[draws].mean(axis=1) <
                                    target[draws].mean(axis=1)))),
        singles_minus_target=dict(mean=float(per_protein[:, classes['singles']].mean()-target.mean()),
                                  lo=float(np.quantile((per_protein[:, classes['singles']].mean(axis=1) -
                                                        target)[draws].mean(axis=1), .025)),
                                  hi=float(np.quantile((per_protein[:, classes['singles']].mean(axis=1) -
                                                        target)[draws].mean(axis=1), .975))),
        proteins_where_best_pair_beats_target=int((best_pair < target).sum()),
        proteins_where_oracle_beats_target=int((best_any < target).sum()),
        per_protein_oracle_gap=dict(mean=float(gap.mean()), lo=float(np.quantile(gap_boot, .025)),
                                    hi=float(np.quantile(gap_boot, .975)),
                                    quantiles=np.quantile(gap, [.25, .5, .75]).tolist()),
        per_protein_pair_gap=dict(mean=float((target-best_pair).mean()),
                                  lo=float(np.quantile(pair_gap, .025)),
                                  hi=float(np.quantile(pair_gap, .975))),
        per_window_oracle_gap=float((mat[:, 0]-mat.min(axis=1)).mean()),
        per_window_oracle_share_of_target=float((mat[:, 0]-mat.min(axis=1)).mean()/mat[:, 0].mean()),
        per_window_best_context_gap=float((mat[:, 0]-mat[:, 1:].min(axis=1)).mean()))


def main():
    src = DEST/f'{STEM}_raw.json'
    raw = json.loads(src.read_bytes())
    lib = json.loads((DEST/f'{STEM}_config.json').read_bytes())['library']
    labels = ['+'.join(map(str, s)) if s else 'none' for s in lib]
    classes = dict(target_only=[0],
                   singles=[i for i, s in enumerate(lib) if len(s) == 1],
                   pairs=[i for i, s in enumerate(lib) if len(s) == 2])
    rng = np.random.default_rng(SEED)
    out = dict(source_sha256=digest(src), analysis_source_sha256=digest(Path(__file__).resolve()),
               seed=SEED, library_labels=labels, per_task={})
    for q in (0, 1):
        out['per_task'][str(q)] = {split: analyse_split(raw[split], q, classes, rng)
                                   for split in ('train', 'validation')}
        ctx = list(range(1, len(lib)))
        mtr = np.array([[r['scores'][i] for i in ctx] for r in raw['train'] if r['task'] == q]).mean(axis=0)
        mva = np.array([[r['scores'][i] for i in ctx] for r in raw['validation'] if r['task'] == q]).mean(axis=0)
        r = float(np.corrcoef(ranks(mtr), ranks(mva))[0, 1])
        null = np.array([abs(np.corrcoef(ranks(mtr[rng.permutation(len(mtr))]), ranks(mva))[0, 1])
                         for _ in range(10000)])
        out['per_task'][str(q)]['rank_transfer_context_only'] = dict(
            spearman=r, null_abs_95=float(np.quantile(null, .95)),
            null_prob_ge_observed=float(np.mean(null >= abs(r))))
    with (DEST/f'{STEM}_analysis.json').open('x') as f:
        json.dump(out, f, allow_nan=False, indent=1)
    for q, v in out['per_task'].items():
        print('task', q)
        for split in ('train', 'validation'):
            s = v[split]
            print(' ', split, 'class', {k: round(x, 5) for k, x in s['class_crps'].items()},
                  'pairs-target', round(s['pairs_minus_target']['mean'], 6))
            print('   oracle gap/protein', round(s['per_protein_oracle_gap']['mean'], 5),
                  'window', round(s['per_window_oracle_gap'], 5),
                  'share', round(s['per_window_oracle_share_of_target'], 3),
                  'proteins oracle beats target', s['proteins_where_oracle_beats_target'],
                  '/', s['proteins'])
        print('  rank transfer', v['rank_transfer_context_only'])
    print('analysis', digest(DEST/f'{STEM}_analysis.json'))


if __name__ == '__main__':
    main()