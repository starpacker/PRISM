"""P2 acceptance: does task identity condition the mapping on unseen real proteins?

Pre-registered before any validation trajectory is read for this study.  The
question is the §9.2 task-conditioning gate, on real mdCATH data:

    same protein, same budget, is the task-matched ("diagonal") context mapping
    significantly better than a task-shuffled ("off-diagonal") mapping, with a
    paired protein-clustered interval that does not cross zero?

The frozen 60/20 cohort, the two T01 target pairs, the 16 ns observation window,
the 10 ns horizon, the 9 non-overlapping windows, the 11-subset library and the
generation seed are the already-frozen cohort study (`mdcath_cohort_scale`).
Nothing about the cohort, the split, the tasks or the metric is chosen here.

Three mappings per task q, all the same width so the budget is matched:

* ``diag``  target_q + the four fixed context distances of task q   (task-matched)
* ``off``   target_q + the four fixed context distances of task 3-q (task-shuffled)
* ``rand``  target_q + four random same-separation distances of task q (control)

Because the two frozen task families only give two real families here, passing
this test cannot by itself satisfy the gate's ">= 3 mechanism families" clause;
the three synthetic families of P1 are the other, independent evidence.  The
diagonal condition is bit-identical to the cohort study, so its scores must
reproduce the frozen cohort raw trace exactly - that is the integrity check.
"""
import json
from hashlib import sha256
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from v2_p2_atlas import ROOT, crps, fit_arrays
from v2_p4_mdcath_pilot import TokenDynamics, digest, generate, load
from v2_p3_mdcath_pointer import LIBRARY

DEST = ROOT/'results/v2/p2'
STEM = 'p2_acceptance'
COHORT = ROOT/'results/v2/p3/mdcath_cohort_scale_config.json'
COHORT_SHA = '0dc57ea0bfe6605e3d59f1462966fc8c90e6d7ad46b8aed3ee20e7b7ee9d3305'
COHORT_RAW = ROOT/'results/v2/p3/mdcath_cohort_scale_raw.json'
SPLIT_SHA = '71296e0013693548f477f8cd3685f72ca2b047fa20df116cf5c099c767d67679'
GENERATION_SEED = 20261201          # the cohort study's generation seed, so diag reproduces it
ANALYSIS_SEED = 20261207
CONFIG = dict(
    question='does the task-matched context mapping beat a task-shuffled mapping on unseen '
             'proteins at matched budget, with a protein-clustered paired interval excluding zero',
    cohort_config_sha256=COHORT_SHA, canonical_split_sha256=SPLIT_SHA,
    cohort='the frozen 60 train / 20 validation mdCATH cohort, unchanged',
    tasks='the frozen T01 target pairs [[1,5],[4,5]] and [[2,5],[3,5]]',
    protocol='W=16 ns observed history, 10 ns horizon, 9 non-overlapping windows (27-frame '
             'spacing), 32 sample paths, 1 ns grid, ridge 1e-4, history 4 frames',
    mappings=dict(
        diag='target_q + four fixed context distances of task q (task-matched)',
        off='target_q + four fixed context distances of task 3-q (task-shuffled)',
        rand='target_q + four random same-separation distances of task q (control)'),
    budget='all mappings have the target plus four context variables; subsets are shared, so '
           'every diagonal/off/random cell is width-matched within a subset',
    metric='protein-macro time-averaged CRPS (nm), lower is better',
    contrast='off minus diag: positive means the task-matched mapping is better',
    gate='P2 task-conditioning is met on real data only if, for BOTH tasks, the macro over the '
         'ten context subsets has a 95% protein-clustered paired bootstrap interval entirely '
         'above zero.  Two real families cannot satisfy the >= 3 mechanism-family clause, so '
         'even a pass is reported as limited corroboration alongside the three synthetic families',
    generation_seed=GENERATION_SEED, analysis_seed=ANALYSIS_SEED, bootstrap_resamples=10000,
    integrity='the diagonal condition must reproduce the frozen cohort validation scores exactly',
    leakage='only the frozen validation proteins are scored; the canonical test fold is never read',
    decision='if off - diag is not reliably positive, task conditioning on real data is not '
             'supported and P2 acceptance is not granted')


def save(part, obj):
    with (DEST/f'{STEM}_{part}.json').open('x') as f:
        json.dump(obj, f, allow_nan=False, separators=(',', ':'))


def frozen():
    if digest(COHORT) != COHORT_SHA:
        raise ValueError('frozen cohort configuration changed')
    if digest(ROOT/'data/splits/global_canonical.json') != SPLIT_SHA:
        raise ValueError('canonical split changed')
    base = json.loads(COHORT.read_bytes())
    if base['canonical_split_sha256'] != SPLIT_SHA or base['seed'] != GENERATION_SEED:
        raise ValueError('cohort study was frozen with another split or seed')
    return base


def series_by_mapping(values, cohort):
    """Per system, per task, the three matched-width series (columns = target + 4 context)."""
    out = {}
    for item in cohort:
        s = item['system']
        v = values[s]
        out[s] = {}
        for q in (0, 1):
            target = v[q, 'target']
            out[s]['diag', q] = np.column_stack((target, v[q, 'fixed'][:, 1:]))
            out[s]['off', q] = np.column_stack((target, v[1-q, 'fixed'][:, 1:]))
            out[s]['rand', q] = np.column_stack((target, v[q, 'random'][:, 1:]))
    return out


def cols(subset):
    return [0, *[v+1 for v in subset]]


def fit_all(data, systems, cfg, h):
    return {(m, q, i): TokenDynamics.fit(*fit_arrays(
                [data[s][m, q][:, cols(sub)] for s in systems], h), ridge=cfg['ridge'])
            for m in ('diag', 'off', 'rand') for q in (0, 1)
            for i, sub in enumerate(LIBRARY)}


def trace(data, systems, models, cfg, h):
    L, S, step = cfg['horizon'], cfg['samples'], cfg['spacing_frames']
    rows = []
    for s in systems:
        for q in (0, 1):
            truth_series = data[s]['diag', q][:, 0]       # target_q is the same series in every mapping
            for j in range(cfg['observations_ns'], len(truth_series)-L, step):
                truth = truth_series[j+1:j+1+L]
                for m in ('diag', 'off', 'rand'):
                    initial = data[s][m, q][j-h+1:j+1].copy()
                    for i, sub in enumerate(LIBRARY):
                        paths = generate(models[m, q, i], initial[:, cols(sub)], L, S,
                                         np.random.SeedSequence([GENERATION_SEED, q, j]))[:, :, 0]
                        rows.append(dict(system=s, task=q, mapping=m, subset=i, start=j,
                                         brier=float(crps(paths, truth).mean())))
    return rows


def matrix(rows, q):
    """(proteins, mappings, subsets) protein-macro CRPS plus window-level cache for integrity."""
    sub = [r for r in rows if r['task'] == q]
    prot = sorted({r['system'] for r in sub})
    maps = ('diag', 'off', 'rand')
    M = np.full((len(prot), len(maps), len(LIBRARY)), np.nan)
    for pi, p in enumerate(prot):
        for mi, m in enumerate(maps):
            for si in range(len(LIBRARY)):
                vals = [r['brier'] for r in sub if r['system'] == p and r['mapping'] == m
                        and r['subset'] == si]
                if vals:
                    M[pi, mi, si] = np.mean(vals)
    return prot, M


def interval(values, draws):
    boot = values[draws].mean(axis=1)
    return dict(mean=float(values.mean()), lo=float(np.quantile(boot, .025)),
                hi=float(np.quantile(boot, .975)), prob_positive=float(np.mean(boot > 0)),
                proteins=int(len(values)))


def main():
    start = perf_counter()
    if (DEST/f'{STEM}_raw.json').exists():
        raise FileExistsError(STEM)
    base = frozen()
    cfg = dict(base, **CONFIG)
    cfg['history'] = 4
    cp = DEST/f'{STEM}_config.json'
    doc = dict(CONFIG, cohort_config_sha256=COHORT_SHA, cohort_records_sha256=sha256(
        json.dumps(base['cohort_records'], sort_keys=True).encode()).hexdigest())
    if cp.exists():
        if json.loads(cp.read_bytes()) != doc:
            raise ValueError('frozen acceptance protocol differs')
    else:
        save('config', doc)
    print('Frozen acceptance', digest(cp), flush=True)

    timers, tick = {}, perf_counter()
    train_rows = base['cohort_records']['train']
    values, _, _ = load(train_rows, cfg['temperature'], cfg)
    train = series_by_mapping(values, train_rows)
    timers['train_projection'] = perf_counter()-tick
    tick = perf_counter()
    models = fit_all(train, list(train), cfg, cfg['history'])
    timers['full_fit'] = perf_counter()-tick
    del train, values

    tick = perf_counter()
    val_rows = base['cohort_records']['validation']
    values, _, _ = load(val_rows, cfg['temperature'], cfg)
    valid = series_by_mapping(values, val_rows)
    timers['validation_projection'] = perf_counter()-tick
    tick = perf_counter()
    rows = trace(valid, list(valid), models, cfg, cfg['history'])
    timers['validation_trace'] = perf_counter()-tick

    # Integrity: the diagonal condition is the cohort study.  Match the frozen raw trace.
    cohort_raw = json.loads(COHORT_RAW.read_bytes())['validation']
    frozen_scores = {(r['system'], r['task'], r['start'], r['subset']): r['scores'][0]
                     for r in cohort_raw}
    diffs = []
    missing = 0
    for r in rows:
        if r['mapping'] != 'diag':
            continue
        key = (r['system'], r['task'], r['start'], r['subset'])
        if key in frozen_scores:
            diffs.append(abs(r['brier']-frozen_scores[key]))
        else:
            missing += 1
    integrity = dict(matched=len(diffs), unmatched=missing,
                     max_abs_diff=float(max(diffs)) if diffs else None)

    rng = np.random.default_rng([ANALYSIS_SEED])
    out = dict(integrity=integrity, per_task={})
    for q in (0, 1):
        prot, M = matrix(rows, q)
        draws = rng.integers(0, len(prot), size=(CONFIG['bootstrap_resamples'], len(prot)))
        ctx = list(range(1, len(LIBRARY)))           # the ten context subsets; index 0 is target-only
        diag, off, rnd = M[:, 0, :], M[:, 1, :], M[:, 2, :]
        # primary: task-matched versus task-shuffled, macro over the ten context subsets
        delta = (off[:, ctx]-diag[:, ctx]).mean(axis=1)
        out['per_task'][str(q)] = dict(
            proteins=len(prot), windows=len({(r['system'], r['start']) for r in rows if r['task'] == q}),
            macro_diag=float(diag[:, ctx].mean()), macro_off=float(off[:, ctx].mean()),
            macro_rand=float(rnd[:, ctx].mean()),
            macro_target_only=float(diag[:, 0].mean()),
            off_minus_diag=interval(delta, draws),
            diag_minus_random=interval((rnd[:, ctx]-diag[:, ctx]).mean(axis=1), draws),
            context_minus_target=interval((diag[:, 0][:, None]-diag[:, ctx]).mean(axis=1), draws),
            per_subset_off_minus_diag={
                '+'.join(map(str, LIBRARY[i])) if LIBRARY[i] else 'none':
                interval((off[:, i]-diag[:, i]), draws) for i in ctx},
            per_protein_off_minus_diag_positive=int((delta > 0).sum()))
    files = [Path(__file__).resolve(), ROOT/'scripts/v2_p4_mdcath_pilot.py', ROOT/'scripts/v2_p2_atlas.py',
             ROOT/'scripts/v2_p3_mdcath_pointer.py', ROOT/'prism/data.py', ROOT/'prism/v2/dynamics.py']
    save('raw', dict(config_sha256=digest(cp), head=subprocess.check_output(
            ['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
        source_sha256={str(p.relative_to(ROOT)): digest(p) for p in files},
        integrity=integrity, rows=rows, analysis=out, timings_s=timers,
        elapsed_s=perf_counter()-start, failures=[]))
    for q, v in out['per_task'].items():
        print('task', q, 'diag', round(v['macro_diag'], 5), 'off', round(v['macro_off'], 5),
              'rand', round(v['macro_rand'], 5), 'target', round(v['macro_target_only'], 5),
              'off-diag', v['off_minus_diag'], flush=True)
    print('integrity', integrity, timers, flush=True)
    print('Raw', digest(DEST/f'{STEM}_raw.json'), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        import traceback
        if not (DEST/f'{STEM}_failure.json').exists():
            save('failure', dict(traceback=traceback.format_exc()))
        raise