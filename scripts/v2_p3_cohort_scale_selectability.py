"""Is any subset gain selectable without labels? Within-protein held-out selection (read-only)."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

DEST = Path('/liuyutian/PRISM/results/v2/p3')
STEM = 'mdcath_cohort_scale'
SEED = 20261203


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def main():
    src = DEST/f'{STEM}_raw.json'
    raw = json.loads(src.read_bytes())
    lib = json.loads((DEST/f'{STEM}_config.json').read_bytes())['library']
    labels = ['+'.join(map(str, s)) if s else 'none' for s in lib]
    pairs_idx = [i for i, s in enumerate(lib) if len(s) == 2]
    rng = np.random.default_rng(SEED)
    out = dict(source_sha256=digest(src), analysis_source_sha256=digest(Path(__file__).resolve()),
               seed=SEED, library_labels=labels, design=dict(
                   within_protein='select on even-numbered windows, score on odd, and the reverse; symmetrised',
                   cross_protein='select on all training proteins, apply unchanged to each validation protein',
                   why='per-protein adaptation is the deployment unit; task-level selection is the fallback'),
               per_task={})
    for q in (0, 1):
        out['per_task'][str(q)] = {}
        for split in ('train', 'validation'):
            sub = [r for r in raw[split] if r['task'] == q]
            prot = sorted({r['system'] for r in sub})
            gains, pair_gains, picks = [], [], []
            for p in prot:
                w = np.array([r['scores'] for r in sub if r['system'] == p])
                for a, b in ((np.arange(0, len(w), 2), np.arange(1, len(w), 2)),
                             (np.arange(1, len(w), 2), np.arange(0, len(w), 2))):
                    if len(a) < 2 or len(b) < 1:
                        continue
                    j = int(w[a].mean(axis=0).argmin())
                    jp = int(w[a][:, pairs_idx].mean(axis=0).argmin())
                    gains.append(float(w[b, j].mean()-w[b, 0].mean()))
                    pair_gains.append(float(w[b, pairs_idx[jp]].mean()-w[b, 0].mean()))
                    picks.append(j)
            gains, pair_gains = np.array(gains), np.array(pair_gains)
            draws = rng.integers(0, len(gains), size=(10000, len(gains)))
            boot = gains[draws].mean(axis=1)
            out['per_task'][str(q)][split] = dict(
                proteins=len(prot), selection_blocks=len(gains),
                gain_vs_target=dict(mean=float(gains.mean()), lo=float(np.quantile(boot, .025)),
                                    hi=float(np.quantile(boot, .975)),
                                    prob_improves=float(np.mean(boot < 0))),
                pair_only_gain=dict(mean=float(pair_gains.mean()),
                                    lo=float(np.quantile(pair_gains[draws].mean(axis=1), .025)),
                                    hi=float(np.quantile(pair_gains[draws].mean(axis=1), .975)),
                                    prob_improves=float(np.mean(pair_gains[draws].mean(axis=1) < 0))),
                fraction_blocks_improving=float(np.mean(gains < 0)),
                picks={labels[i]: int(picks.count(i)) for i in range(len(lib)) if picks.count(i)})
        # Cross-protein: apply the training argmin to validation unchanged.
        tr = np.array([r['scores'] for r in raw['train'] if r['task'] == q])
        va = np.array([r['scores'] for r in raw['validation'] if r['task'] == q])
        j = int(tr.mean(axis=0).argmin())
        vp = [r['system'] for r in raw['validation'] if r['task'] == q]
        per = np.array([np.mean([v['scores'][j] for v in raw['validation']
                                 if v['task'] == q and v['system'] == p]) -
                        np.mean([v['scores'][0] for v in raw['validation']
                                 if v['task'] == q and v['system'] == p]) for p in sorted(set(vp))])
        draws = rng.integers(0, len(per), size=(10000, len(per)))
        out['per_task'][str(q)]['cross_protein'] = dict(
            selected=labels[j], validation_gain=dict(mean=float(per.mean()),
                lo=float(np.quantile(per[draws].mean(axis=1), .025)),
                hi=float(np.quantile(per[draws].mean(axis=1), .975))),
            proteins_improving=int((per < 0).sum()), proteins=int(len(per)))
    with (DEST/f'{STEM}_selectability.json').open('x') as f:
        json.dump(out, f, allow_nan=False, indent=1)
    for q, v in out['per_task'].items():
        print('task', q)
        for split in ('train', 'validation'):
            s = v[split]
            print(' ', split, 'gain', round(s['gain_vs_target']['mean'], 6),
                  [round(s['gain_vs_target']['lo'], 6), round(s['gain_vs_target']['hi'], 6)],
                  'P', round(s['gain_vs_target']['prob_improves'], 3),
                  'pairs', round(s['pair_only_gain']['mean'], 6),
                  'picks', s['picks'])
        print('  cross', v['cross_protein'])
    print('selectability', digest(DEST/f'{STEM}_selectability.json'))


if __name__ == '__main__':
    main()
