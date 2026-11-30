"""Separate cohort from dynamics-fit strength in the flat utility landscape (read-only)."""
import itertools
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from v2_p4_mdcath_pilot import ROOT, digest, load, path
from v2_p3_mdcath_pointer import (CONFIG, DEST, LIBRARY, STEM, assemble, fit, save, trace)

SEED = CONFIG['seed']


def main():
    c = json.loads(path('config').read_bytes())
    if digest(path('config')) != CONFIG['parent_config_sha256']:
        raise ValueError('parent configuration changed')
    if (DEST/f'{STEM}_attribution.json').exists():
        raise FileExistsError('attribution exists')
    values, metadata, _ = load(c['cohort']['train'], 320, c)
    tr = assemble(values, metadata, c['cohort']['train'])
    del values, metadata
    full = fit(tr, list(tr), c)
    a_rows = trace(tr, list(tr), full, c, CONFIG['training_trace_spacing_frames'])
    values, metadata, _ = load(c['cohort']['validation'], 320, c)
    va = assemble(values, metadata, c['cohort']['validation'])
    del values, metadata
    d_rows = trace(va, list(va), full, c, c['eval_spacing_frames'])
    b_acc = {}
    for held in tr:
        models = fit(tr, [s for s in tr if s != held], c)
        for row in trace(va, list(va), models, c, c['eval_spacing_frames']):
            key = (row['system'], row['task'], row['start'])
            b_acc.setdefault(key, []).append(row['scores'])
    b_rows = [dict(system=k[0], task=k[1], start=k[2], scores=np.mean(v, axis=0).tolist())
              for k, v in sorted(b_acc.items())]
    labels = ['+'.join(map(str, s)) if s else 'none' for s in LIBRARY]
    design = {'A_train_protein_full_models': a_rows, 'B_val_protein_loo_models': b_rows,
              'C_train_protein_loo_models': json.loads((DEST/f'{STEM}_raw.json').read_bytes())['training'],
              'D_val_protein_full_models': d_rows}
    out = dict(source_sha256=digest(path('config')), analysis_source_sha256=digest(Path(__file__).resolve()),
               design_note='A/C same cohort differ in fit strength; C/B same fit strength differ in cohort',
               cells={}, per_task={})
    for name, rows in design.items():
        s = np.array([r['scores'] for r in rows])
        out['cells'][name] = dict(rows=len(rows), crps=float(s.mean()),
            spread_best_worst=float(s.mean(axis=0).max()-s.mean(axis=0).min()))
        out['per_task'].setdefault(name, {})
        for q in (0, 1):
            sq = np.array([r['scores'] for r in rows if r['task'] == q])
            m = sq.mean(axis=0)
            out['per_task'][name][str(q)] = dict(
                rows=len(sq), mean_crps=dict(zip(labels, m.tolist())), argmin=labels[int(m.argmin())],
                target_minus_best=float(m[0]-m.min()),
                spread=float(m.max()-m.min()),
                best_pair_plus_context=float(m[[labels.index(l) for l in labels if '+' in l]].min()-m[0]),
                seed_sd_of_mean=float(sq.std(axis=0).mean()))
    save('attribution', out)
    for name in design:
        print(name, flush=True)
        for q, v in out['per_task'][name].items():
            print('  task', q, v['argmin'], 'gap', round(v['target_minus_best'], 5),
                  'spread', round(v['spread'], 5), 'pairs', round(v['best_pair_plus_context'], 5), flush=True)
    print('Attribution', digest(DEST/f'{STEM}_attribution.json'), flush=True)


if __name__ == '__main__':
    main()
