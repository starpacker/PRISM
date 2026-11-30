"""Where the pointer pilot loses its learning signal (read-only diagnosis)."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

ROOT = Path('/liuyutian/PRISM')
DEST = ROOT/'results/v2/p3'
STEM = 'mdcath_pointer_dev'


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def main():
    src = DEST/f'{STEM}_raw.json'
    raw = json.loads(src.read_bytes())
    lib = json.loads((DEST/f'{STEM}_config.json').read_bytes())['library']
    labels = ['+'.join(map(str, s)) if s else 'none' for s in lib]
    train, evaluations = raw['training'], raw['evaluation']
    out = dict(source_sha256=digest(src), analysis_source_sha256=digest(Path(__file__).resolve()),
               library_labels=labels, train_fixed_subset=raw['train_fixed_subset'], per_task={})
    for q in (0, 1):
        tr = np.array([r['scores'] for r in train if r['task'] == q])
        ev = np.array([r['scores'] for r in evaluations if r['task'] == q])
        tr_prot = [r['system'] for r in train if r['task'] == q]
        ev_prot = [r['system'] for r in evaluations if r['task'] == q]
        prot = sorted(set(tr_prot))
        # Between-protein vs within-protein structure of the ranking.
        by_prot = np.array([tr[[p == s for s in tr_prot]].mean(axis=0) for p in prot])
        prot_arg = by_prot.argmin(axis=1)
        within = tr - np.array([by_prot[prot.index(s)] for s in tr_prot])
        window_arg = tr.argmin(axis=1)
        ev_arg = ev.argmin(axis=1)
        counts = lambda ids: {labels[i]: int((ids == i).sum()) for i in range(len(lib)) if (ids == i).any()}
        target = 0
        gaps = by_prot[:, prot_arg]  # unused, kept for shape sanity
        del gaps
        best = int(tr.mean(axis=0).argmin())
        diff = tr[:, target] - tr[:, best]
        # Does the within-protein ranking agree with the between-protein ranking?
        out['per_task'][str(q)] = dict(
            windows_train=int(len(tr)), windows_eval=int(len(ev)), proteins_train=len(prot),
            mean_crps_train={labels[i]: float(tr[:, i].mean()) for i in range(len(lib))},
            mean_crps_eval={labels[i]: float(ev[:, i].mean()) for i in range(len(lib))},
            train_argmin=labels[best], eval_argmin=labels[int(ev.mean(axis=0).argmin())],
            window_argmin_counts_train=counts(window_arg),
            window_argmin_counts_eval=counts(ev_arg),
            protein_argmin_counts={labels[i]: int((prot_arg == i).sum()) for i in range(len(lib)) if (prot_arg == i).any()},
            fraction_windows_matching_task_argmin_train=float((window_arg == best).mean()),
            fraction_windows_matching_task_argmin_eval=float((ev_arg == best).mean()),
            best_action_agreement_between_splits=float(np.mean([np.array_equal(by_prot[i].argsort()[:3], ev.mean(axis=0).argsort()[:3])
                                                               for i in range(len(prot))])),
            within_protein_sd_of_paired_diff=float(np.std(diff)),
            between_protein_sd_of_paired_diff=float(np.std([tr[[s == p for s in tr_prot], best].mean() -
                                                            tr[[s == p for s in tr_prot], target].mean() for p in prot])),
            paired_diff_target_minus_best=dict(train_mean=float(diff.mean()),
                                               eval_mean=float((ev[:, target] - ev[:, best]).mean()),
                                               eval_per_protein_sd=float(np.std([ev[[s == p for s in ev_prot], target].mean() -
                                                                                 ev[[s == p for s in ev_prot], best].mean() for p in sorted(set(ev_prot))]))),
            eval_oracle_gain_vs_target=float((ev[:, target] - ev.min(axis=1)).mean()),
            within_protein_overlap='adjacent windows share 10 of 11 frames at spacing 9'
        )
    with (DEST/f'{STEM}_diagnostics.json').open('x') as f:
        json.dump(out, f, allow_nan=False, indent=1)
    print(json.dumps(out['per_task'], indent=1))
    print('diagnostics', digest(DEST/f'{STEM}_diagnostics.json'))


if __name__ == '__main__':
    main()
