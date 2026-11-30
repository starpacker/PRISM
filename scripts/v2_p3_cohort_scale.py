"""Is the candidate ranking stable across protein sets? Cross-fitted mdCATH T01 study.

Frozen before any trajectory is read. Same 11-subset library and same 10 ns protocol as the
first pointer pilot, so the only changes are cohort size and non-overlapping windows.
"""
import itertools
import json
from hashlib import sha256
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from v2_p2_atlas import ROOT, crps, fit_arrays
from v2_p4_mdcath_pilot import TokenDynamics, digest, generate, load, path
from v2_mdcath_parallel import source
from v2_p3_mdcath_pointer import LIBRARY, assemble

DEST = ROOT/'results/v2/p3'
STEM = 'mdcath_cohort_scale'
PARENT = '4a727f31beaf54eacb632bc80f1f12730e5895e4116d2a2529b7cf89c4cdc5bf'
SPLIT = '71296e0013693548f477f8cd3685f72ca2b047fa20df116cf5c099c767d67679'
SEED = 20261201
CONFIG = dict(parent_config_sha256=PARENT, canonical_split_sha256=SPLIT, seed=SEED,
    temperature=320, frames=251, observations_ns=16, history=4, horizon=10, samples=32,
    spacing_frames=27, folds=5, ridge=1e-4,
    targets=[[[1, 5], [4, 5]], [[2, 5], [3, 5]]], candidate_mapping=['target', 'fixed', 'random'],
    library=[list(s) for s in LIBRARY], cohort={'train': 60, 'validation': 20},
    cohort_rule='canonical split, 60-150 residues, 320 K replica 0 with >=251 frames, one cluster per protein',
    question='does the per-subset CRPS ranking transfer across protein sets at ~8x the original cohort',
    transfer_metrics='within-train half-split Spearman; train-to-validation Spearman; best-subset agreement; '
                     'protein bootstrap of target-minus-best gap in both cohorts',
    decision='if the ranking does not transfer, the proposer is data-limited and its architecture is not the issue')


def save(part, obj):
    with (DEST/f'{STEM}_{part}.json').open('x') as f:
        json.dump(obj, f, allow_nan=False, separators=(',', ':'))


def freeze():
    split = ROOT/'data/splits/global_canonical.json'
    inventory = ROOT/'results/v2/p0/dataset_inventory.json'
    if digest(split) != SPLIT:
        raise ValueError('canonical split changed')
    rows = {r['system']: r for r in json.loads(inventory.read_bytes())['systems']['mdCATH']}
    cohort, used = {}, set()
    records = json.loads(split.read_bytes())['systems']
    for fold, count in CONFIG['cohort'].items():
        eligible = []
        for rec in records:
            if rec['dataset'] != 'mdCATH' or rec['split'] != fold or rec['cluster'] in used:
                continue
            if not 60 <= rec['n_residues'] <= 150:
                continue
            item = rows.get(rec['system'])
            if not item or item['error']:
                continue
            files = {f['path'].split(':', 1)[1]: f for f in item['files']}
            rep = files.get(f'{rec["system"]}/{CONFIG["temperature"]}/0')
            if not rep or rep['error'] or rep['dt_ps'] != 1000 or rep['n_frames'] < CONFIG['frames']:
                continue
            eligible.append(dict(rec, path=rep['path'].split(':', 1)[0]))
        ordered = sorted(eligible, key=lambda r: (sha256(f'{SEED}:{r["cluster"]}'.encode()).hexdigest(),
                                                  r['system']))
        cohort[fold] = []
        for row in ordered:
            if row['cluster'] in used:
                continue
            used.add(row['cluster'])
            cohort[fold].append(dict(row, source=source(row['path'])))
            if len(cohort[fold]) == count:
                break
        if len(cohort[fold]) != count:
            raise RuntimeError(f'insufficient eligible {fold} clusters')
    return dict(CONFIG, inventory_sha256=digest(inventory),
                cohort_records=cohort, fold_of={r['system']: int(sha256(
                    f'fold:{r["cluster"]}'.encode()).hexdigest(), 16) % CONFIG['folds']
                    for fold in ('train',) for r in cohort[fold]})


def models_for(proteins, systems, ridge, h):
    return {(q, i): TokenDynamics.fit(*fit_arrays(
        [proteins[s][q][0][:, [0, *[v+1 for v in subset]]] for s in systems], h), ridge=ridge)
        for q, i, subset in ((q, i, s) for q in range(2) for i, s in enumerate(LIBRARY))}


def trace(proteins, systems, models, cfg):
    h, L, S, step_ns = (cfg[k] for k in ('history', 'horizon', 'samples', 'spacing_frames'))
    rows = []
    for s in systems:
        for q, (series, pairs, graph) in enumerate(proteins[s]):
            for j in range(cfg['observations_ns'], len(series)-L, step_ns):
                initial = series[j-h+1:j+1].copy()
                scores = []
                for i, subset in enumerate(LIBRARY):
                    paths = generate(models[q, i], initial[:, [0, *[v+1 for v in subset]]], L, S,
                                     np.random.SeedSequence([cfg['seed'], q, j]))[:, :, 0]
                    scores.append(float(crps(paths, series[j+1:j+1+L, 0]).mean()))
                rows.append(dict(system=s, task=q, start=j, scores=scores,
                                 features=np.column_stack((pairs, initial.mean(axis=0),
                                                           initial.std(axis=0), initial[-1]-initial[0],
                                                           np.ones(len(pairs)))).tolist(),
                                 graph=graph.tolist()))
    return rows


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def analyse(train_rows, val_rows, cfg, train_proteins, fold_of):
    np_ = ['+'.join(map(str, s)) if s else 'none' for s in LIBRARY]
    out = dict(library_labels=np_, per_task={})
    for q in (0, 1):
        tr = np.array([r['scores'] for r in train_rows if r['task'] == q])
        va = np.array([r['scores'] for r in val_rows if r['task'] == q])
        tr_p = [r['system'] for r in train_rows if r['task'] == q]
        va_p = [r['system'] for r in val_rows if r['task'] == q]
        prot_tr = sorted(set(tr_p))
        prot_va = sorted(set(va_p))
        by_tr = np.array([tr[[s == p for s in tr_p]].mean(axis=0) for p in prot_tr])
        by_va = np.array([va[[s == p for s in va_p]].mean(axis=0) for p in prot_va])
        m_tr, m_va = tr.mean(axis=0), va.mean(axis=0)
        # Within-training half split, by protein-level hash, to ask whether the ranking is even self-consistent.
        half = {p: int(sha256(f'half:{p}'.encode()).hexdigest(), 16) % 2 for p in prot_tr}
        m_half = [tr[[half[s] == k for s in tr_p]].mean(axis=0) for k in (0, 1)]
        folds = np.array([fold_of[p] for p in prot_tr])
        m_fold = [by_tr[folds == k].mean(axis=0) for k in range(cfg['folds'])]
        rng = np.random.default_rng(cfg['seed'])
        draws = rng.integers(0, len(prot_tr), size=(10000, len(prot_tr)))
        gap_tr = by_tr[:, 0]-by_tr.min(axis=1)
        gap_va = by_va[:, 0]-by_va.min(axis=1)
        boot_tr = gap_tr[draws].mean(axis=1)
        draws_v = rng.integers(0, len(prot_va), size=(10000, len(prot_va)))
        boot_va = gap_va[draws_v].mean(axis=1)
        out['per_task'][str(q)] = dict(
            proteins_train=len(prot_tr), proteins_validation=len(prot_va),
            windows_train=int(len(tr)), windows_validation=int(len(va)),
            mean_train=dict(zip(np_, m_tr.tolist())), mean_validation=dict(zip(np_, m_va.tolist())),
            argmin_train=np_[int(m_tr.argmin())], argmin_validation=np_[int(m_va.argmin())],
            spread_train=float(m_tr.max()-m_tr.min()), spread_validation=float(m_va.max()-m_va.min()),
            spearman_half_split=spearman(*m_half),
            spearman_train_vs_validation=spearman(m_tr, m_va),
            spearman_fold_pairs=[spearman(m_fold[i], m_fold[j])
                                 for i, j in itertools.combinations(range(cfg['folds']), 2)],
            per_protein_argmin_train={np_[i]: int((by_tr.argmin(axis=1) == i).sum())
                                      for i in range(len(LIBRARY)) if (by_tr.argmin(axis=1) == i).any()},
            train_proteins_matching_train_argmin=float(np.mean(by_tr.argmin(axis=1) == m_tr.argmin())),
            train_proteins_matching_validation_argmin=float(np.mean(by_tr.argmin(axis=1) == m_va.argmin())),
            validation_proteins_matching_train_argmin=float(np.mean(by_va.argmin(axis=1) == m_tr.argmin())),
            validation_proteins_matching_validation_argmin=float(np.mean(by_va.argmin(axis=1) == m_va.argmin())),
            gap_target_minus_best_train=dict(mean=float(gap_tr.mean()),
                                             lo=float(np.quantile(boot_tr, .025)),
                                             hi=float(np.quantile(boot_tr, .975))),
            gap_target_minus_best_validation=dict(mean=float(gap_va.mean()),
                                                  lo=float(np.quantile(boot_va, .025)),
                                                  hi=float(np.quantile(boot_va, .975))),
            within_protein_sd_of_gap_train=float(gap_tr.std()),
            within_protein_sd_of_gap_validation=float(gap_va.std()))
    return out


def main():
    start = perf_counter()
    if (DEST/f'{STEM}_raw.json').exists():
        raise FileExistsError(STEM)
    cfg = freeze()
    cp = DEST/f'{STEM}_config.json'
    if cp.exists():
        if json.loads(cp.read_bytes()) != cfg:
            raise ValueError('frozen cohort differs from new freeze')
    else:
        save('config', cfg)
    print('Frozen cohort', digest(cp), flush=True)
    timers, tick = {}, perf_counter()
    values, metadata, _ = load(cfg['cohort_records']['train'], cfg['temperature'], cfg)
    tr = assemble(values, metadata, cfg['cohort_records']['train'])
    timers['train_projection'] = perf_counter()-tick
    del values, metadata
    fold_of = cfg['fold_of']
    train_rows = []
    tick = perf_counter()
    for fold in range(cfg['folds']):
        held = [s for s in tr if fold_of[s] == fold]
        models = models_for(tr, [s for s in tr if fold_of[s] != fold], cfg['ridge'], cfg['history'])
        train_rows.extend(trace(tr, held, models, cfg))
    timers['cross_fitted_trace'] = perf_counter()-tick
    tick = perf_counter()
    full = models_for(tr, list(tr), cfg['ridge'], cfg['history'])
    timers['full_dynamics_fit'] = perf_counter()-tick
    tick = perf_counter()
    values, metadata, _ = load(cfg['cohort_records']['validation'], cfg['temperature'], cfg)
    va = assemble(values, metadata, cfg['cohort_records']['validation'])
    timers['validation_projection'] = perf_counter()-tick
    del values, metadata
    tick = perf_counter()
    val_rows = trace(va, list(va), full, cfg)
    timers['validation_trace'] = perf_counter()-tick
    analysis = analyse(train_rows, val_rows, cfg, list(tr), fold_of)
    files = [Path(__file__).resolve(), ROOT/'scripts/v2_p4_mdcath_pilot.py', ROOT/'scripts/v2_p2_atlas.py',
             ROOT/'scripts/v2_p3_mdcath_pointer.py', ROOT/'scripts/v2_mdcath_parallel.py',
             ROOT/'prism/data.py', ROOT/'prism/v2/dynamics.py']
    save('raw', dict(config_sha256=digest(cp), head=subprocess.check_output(
            ['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
        source_sha256={str(p.relative_to(ROOT)): digest(p) for p in files},
        train=train_rows, validation=val_rows, analysis=analysis, timings_s=timers,
        elapsed_s=perf_counter()-start, failures=[]))
    for q, v in analysis['per_task'].items():
        print('task', q, 'argmin', v['argmin_train'], '->', v['argmin_validation'],
              'rho_half', round(v['spearman_half_split'], 3),
              'rho_tr_va', round(v['spearman_train_vs_validation'], 3),
              'spread', round(v['spread_train'], 5), round(v['spread_validation'], 5), flush=True)
        print('   gap train', v['gap_target_minus_best_train'], 'val',
              v['gap_target_minus_best_validation'], flush=True)
    print('Raw', digest(DEST/f'{STEM}_raw.json'), timers, flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        import traceback
        if not (DEST/f'{STEM}_failure.json').exists():
            save('failure', dict(traceback=traceback.format_exc()))
        raise