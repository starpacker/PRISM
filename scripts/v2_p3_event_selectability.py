"""Event-level P3 selectability on mdCATH: does spatial context or a longer history
improve first-passage Brier scores?

Frozen before any mdCATH trajectory is read for this study.  The event, its
threshold rule (pooled training quantile times n_CA**(1/3)), its two-frame dwell
and its 10 ns horizon are the already-frozen T11 definitions
(`prism.v2.labels`, `prism.v2.taskspec`).  The only new axes are the candidate
subsets and the retained history length.

Cohort: the frozen 60/20 protein cohort of `v2_p3_cohort_scale.py`, extended to
all of its independent 320 K replicas.  Revision v2 was forced by the v1
coverage guard: with replica 0 only, the sustained two-frame event had 27
training events, below the pre-registered minimum of 30, so v1 correctly fitted
no models (its config is preserved as `..._config_v1.json`).  Replicas are
independent trajectories of the same domain, so they multiply event coverage
without pseudo-replication; folds and bootstraps remain clustered by protein.
"""
import json
from pathlib import Path
import subprocess
from time import perf_counter

import h5py
import numpy as np

from prism import data
from prism.v2.labels import label_future
from prism.v2.taskspec import parse_task
from v2_p2_atlas import ROOT, fit_arrays, programs
from v2_p4_mdcath_pilot import TokenDynamics, digest, generate
from v2_mdcath_parallel import source
from v2_p3_mdcath_pointer import LIBRARY

DEST = ROOT/'results/v2/p3'
STEM = 'mdcath_event_selectability'
COHORT = 'mdcath_cohort_scale_config.json'
COHORT_SHA = '0dc57ea0bfe6605e3d59f1462966fc8c90e6d7ad46b8aed3ee20e7b7ee9d3305'
SPLIT = '71296e0013693548f477f8cd3685f72ca2b047fa20df116cf5c099c767d67679'
SEED = 20261205
CONFIG = dict(
    revision='v2 changes exactly one thing against v1: every independent 320 K replica of each frozen '
             'cohort protein is included, because v1 (replica 0) stopped on the pre-registered '
             'training coverage guard with 27 events < 30 (v1 config preserved as _config_v1.json '
             'and coverage as _coverage_v1.json).  The T11 observable, quantile 0.75, two-frame '
             'dwell, 10 ns horizon, thresholds, windows, guard and scoring are unchanged, so the '
             'v2 comparison is a pure power fix rather than a metric change',
    cohort_config_sha256=COHORT_SHA, canonical_split_sha256=SPLIT, seed=SEED,
    temperature=320, frames=251, horizon=10, samples=32, ridge=1e-4,
    targets=[[[1, 5], [4, 5]], [[2, 5], [3, 5]]], projection_seed=20261201,
    replicas='every 320 K replica with >=251 frames on the 1 ns grid (4 or 5 per protein)',
    history_lengths=[1, 2, 4, 8],
    library=[list(s) for s in LIBRARY],
    event=dict(
        observable='mass-weighted radius of gyration over all protein atoms '
                   '(prism.v2.operators gyration default), the frozen T11 observable',
        direction='above', dwell_frames=2, scale_rule='threshold = q * n_CA**(1/3)',
        quantile_candidates=[0.75],
        quantile_rule='the single frozen T11 quantile; no ladder, so the threshold rule is '
                      'untouched and cannot be tuned to clear the guard',
        risk_set='initial last observed Rg <= threshold (never already in the event state)',
        censoring='administrative at 10 future frames'),
    scoring='mean over the 9 leads of (two-frame-dwell onset CDF - event-by-lead indicator)**2; '
            'protein-macro Brier, lower is better',
    coverage_guard=dict(train_at_risk_min=200, train_events_min=30,
                        validation_at_risk_min=40, validation_events_min=8),
    window_spacing_frames=27,
    windows='the 9 non-overlapping 10 ns windows of the cohort study (last observed frame '
            '16,43,...,232), shared by every history length for a paired comparison',
    clustering='all replicas of one domain share a cross-fitting fold and a bootstrap unit',
    controls='training-event climatology, zero-CDF persistence, target(state=Rg only); '
             'per-window oracle is an upper bound and is never deployed',
    selection='within-protein even/odd window selection and cross-protein transfer of the '
              'training argmin, both reported with a selection-bias check',
    decision='if no subset or history length beats Rg-only out of sample, P3 stops selecting '
             'variables and the negative result is written up')


def save(part, obj):
    with (DEST/f'{STEM}_{part}.json').open('x') as f:
        json.dump(obj, f, allow_nan=False, separators=(',', ':'))


def freeze():
    cp = DEST/COHORT
    if digest(cp) != COHORT_SHA:
        raise ValueError('frozen cohort configuration changed')
    base = json.loads(cp.read_bytes())
    if digest(ROOT/'data/splits/global_canonical.json') != SPLIT:
        raise ValueError('canonical split changed')
    if base['canonical_split_sha256'] != SPLIT:
        raise ValueError('cohort was frozen against another split')
    if base['targets'] != CONFIG['targets'] or base['seed'] != CONFIG['projection_seed']:
        raise ValueError('cohort projection seed or targets differ')
    starts = list(range(base['observations_ns'], base['frames']-CONFIG['horizon'],
                        CONFIG['window_spacing_frames']))
    if len(starts) != 9 or any(b-a < CONFIG['horizon'] for a, b in zip(starts, starts[1:])):
        raise ValueError('window grid is not the frozen non-overlapping grid')
    inventory = {r['system']: r for r in json.loads(
        (ROOT/'results/v2/p0/dataset_inventory.json').read_bytes())['systems']['mdCATH']}
    cohort = {}
    for fold in ('train', 'validation'):
        rows = []
        for rec in base['cohort_records'][fold]:
            item = inventory[rec['system']]
            files = {f['path'].split(':', 1)[1]: f for f in item['files']}
            replicas = []
            for rep in range(5):
                f = files.get(f'{rec["system"]}/{CONFIG["temperature"]}/{rep}')
                if f and not f['error'] and f['dt_ps'] == 1000 and f['n_frames'] >= CONFIG['frames']:
                    replicas.append(rep)
            if len(replicas) < 4:
                raise RuntimeError(f'fewer than four usable replicas: {rec["system"]}')
            rows.extend(dict(rec, replica=r) for r in replicas)
        cohort[fold] = rows
    return dict(CONFIG, window_starts=starts, cohort_records=cohort,
                fold_of=base['fold_of'], proteins={k: sorted({r['system'] for r in v})
                                                   for k, v in cohort.items()})


def key(rec):
    return rec['system'], rec['replica']


def project_event(rec, temperature, cfg):
    """Rg from all protein atoms (T11 observable) plus the four context distances."""
    if source(rec['path']) != rec['source']:
        raise ValueError(f'changed HDF5 source: {rec["system"]}')
    replica = data.inspect_mdcath(rec['path'], temperature, rec['replica'])
    if (replica.system != rec['system'] or not np.isclose(replica.dt_ns, 1.0)
            or replica.n_frames < cfg['frames']):
        raise ValueError(f'trajectory metadata differs from frozen record: {rec["system"]}')
    with h5py.File(replica.path, 'r') as f:
        pdb = data.mdcath_pdb_records(data.md_group(f))
    ca = np.array([i for i, line in enumerate(pdb) if line[12:16].strip() == 'CA'])
    if len(ca) != rec['n_residues']:
        raise ValueError('CA count differs from static residue count')
    sample = data.read_sample(replica, np.arange(cfg['frames']))
    xyz = sample.xyz_nm.astype(float)
    masses, _, _ = data.atom_metadata(replica)
    if len(masses) != xyz.shape[1] or not np.all(masses > 0):
        raise ValueError('atom table does not match coordinates')
    w = masses/masses.sum()
    centre = np.einsum('tnd,n->td', xyz, w)
    rg = np.sqrt(np.einsum('tnd,n->t', (xyz-centre[:, None, :])**2, w))
    xyz_ca = xyz[:, ca]
    _, _, meta = programs(np.arange(len(ca)), cfg['targets'], cfg['projection_seed'])
    context = []
    for task in (0, 1):
        columns = []
        for arm in ('fixed_single', 'random_single'):
            # pairs_in_ca_order is [target, *context]; the target distance is not a candidate
            for pair in np.asarray(meta[f'{arm}:{task}']['pairs_in_ca_order'])[1:]:
                columns.append(np.linalg.norm(xyz_ca[:, pair[0]]-xyz_ca[:, pair[1]], axis=-1))
        context.append(np.column_stack(columns))
    if not np.isfinite(rg).all() or not all(np.isfinite(c).all() for c in context):
        raise ValueError(f'non-finite projection: {rec["system"]}')
    return dict(rg=rg, context=context, n_ca=len(ca))


def event_task(threshold, cfg):
    return parse_task(dict(id='E11', observable={'op': 'gyration'},
        prediction=dict(type='first_passage', threshold=threshold,
                        direction=cfg['event']['direction'],
                        dwell_ns=float(cfg['event']['dwell_frames']), unit='nm',
                        horizon_ns=float(cfg['horizon'])),
        protocol=dict(observed_history_ns=float(max(cfg['history_lengths'])), stride_ns=1.0)))


def onset_cdf(paths, threshold):
    """Ensemble probability of a completed two-frame dwell starting by each lead (T11)."""
    above = np.asarray(paths) > threshold
    return np.logical_or.accumulate(above[:, :-1] & above[:, 1:], axis=1).mean(axis=0)


def cover(values, keys, thresholds, cfg):
    rows = {}
    for k in keys:
        rg, n_ca = values[k]['rg'], values[k]['n_ca']
        task = event_task(thresholds[k], cfg)
        if task.dwell_frames != cfg['event']['dwell_frames'] or task.horizon_frames != cfg['horizon']:
            raise ValueError('event time grid differs from the frozen definition')
        usable = []
        for s in cfg['window_starts']:
            if rg[s] > thresholds[k]:
                continue
            label = label_future(task, rg, s)
            lead = None if not label.event else label.event_frame-s
            truth = np.arange(1, cfg['horizon']) >= (lead if lead is not None else cfg['horizon'])
            usable.append((s, lead, truth))
        rows[k] = dict(at_risk=len(usable), events=sum(l is not None for _, l, _ in usable),
                       windows={s: (l, t) for s, l, t in usable})
    return rows


def choose_quantile(train, cfg):
    scaled = np.concatenate([train[k]['rg']/train[k]['n_ca']**(1/3) for k in train])
    trials = []
    for q in cfg['event']['quantile_candidates']:
        scale = float(np.quantile(scaled, q, method='linear'))
        thresholds = {k: scale*train[k]['n_ca']**(1/3) for k in train}
        rows = cover(train, list(train), thresholds, cfg)
        at_risk = sum(r['at_risk'] for r in rows.values())
        events = sum(r['events'] for r in rows.values())
        trials.append(dict(quantile=q, at_risk=at_risk, events=events))
        guard = cfg['coverage_guard']
        if at_risk >= guard['train_at_risk_min'] and events >= guard['train_events_min']:
            return q, scale, thresholds, rows, trials
    return None, None, None, None, trials


def series(values, k, task):
    v = values[k]
    return np.column_stack((v['rg'], v['context'][task]))


def fit_models(values, keys, cfg, h):
    out = {}
    for q in (0, 1):
        for i, subset in enumerate(LIBRARY):
            cols = [0, *[1+v for v in subset]]
            out[q, i] = TokenDynamics.fit(
                *fit_arrays([series(values, k, q)[:, cols] for k in keys], h), ridge=cfg['ridge'])
    return out


def trace(values, keys, models, cfg, h):
    rows = []
    for k in keys:
        threshold, windows = values[k]['threshold'], values[k]['windows']
        for q in (0, 1):
            base = series(values, k, q)
            for s in cfg['window_starts']:
                if s not in windows:
                    continue
                initial = base[s-h+1:s+1]
                for i, subset in enumerate(LIBRARY):
                    cols = [0, *[1+v for v in subset]]
                    paths = generate(models[q, i], initial[:, cols], cfg['horizon'], cfg['samples'],
                                     np.random.SeedSequence([cfg['seed'], q, s, h]))[:, :, 0]
                    cdf = onset_cdf(paths, threshold)
                    rows.append(dict(system=k[0], replica=k[1], task=q, history=h, subset=i,
                                     start=s, brier=float(np.mean((cdf-windows[s][1])**2)),
                                     cdf=np.round(cdf, 6).tolist()))
    return rows


def main():
    start = perf_counter()
    if (DEST/f'{STEM}_raw.json').exists():
        raise FileExistsError(STEM)
    cfg = freeze()
    cp = DEST/f'{STEM}_config.json'
    if cp.exists():
        if json.loads(cp.read_bytes()) != cfg:
            raise ValueError('frozen protocol differs from the new freeze')
    else:
        save('config', cfg)
    print('Frozen protocol', digest(cp), flush=True)
    timers, tick = {}, perf_counter()
    train_records = cfg['cohort_records']['train']
    train = {}
    for rec in train_records:
        train[key(rec)] = project_event(rec, cfg['temperature'], cfg)
    timers['train_projection'] = perf_counter()-tick
    q, scale, thresholds, coverage, trials = choose_quantile(train, cfg)
    if q is None:
        save('coverage', dict(config_sha256=digest(cp), quantile_trials=trials, chosen_quantile=None,
                              training_scale_nm=None, training_rows=None))
        print('Insufficient training event coverage; no models fit', trials, flush=True)
        return
    for k, r in coverage.items():
        train[k].update(threshold=thresholds[k], windows=r['windows'])
    print('quantile', q, trials, flush=True)

    fold_of = cfg['fold_of']
    train_rows, tick = [], perf_counter()
    for fold in range(5):
        held = [k for k in train if fold_of[k[0]] == fold]
        in_fold = [k for k in train if fold_of[k[0]] != fold]
        for h in cfg['history_lengths']:
            train_rows.extend(trace(train, held, fit_models(train, in_fold, cfg, h), cfg, h))
    timers['cross_fitted_training'] = perf_counter()-tick
    tick = perf_counter()
    full = {h: fit_models(train, list(train), cfg, h) for h in cfg['history_lengths']}
    timers['full_training_fit'] = perf_counter()-tick
    del train

    tick = perf_counter()
    valid = {}
    for rec in cfg['cohort_records']['validation']:
        valid[key(rec)] = project_event(rec, cfg['temperature'], cfg)
    # The validation threshold uses the training-pooled quantile and static topology only.
    thresholds_v = {k: float(scale)*valid[k]['n_ca']**(1/3) for k in valid}
    coverage_v = cover(valid, list(valid), thresholds_v, cfg)
    for k, r in coverage_v.items():
        valid[k].update(threshold=thresholds_v[k], windows=r['windows'])
    timers['validation_projection'] = perf_counter()-tick
    guard = cfg['coverage_guard']
    val_at = sum(r['at_risk'] for r in coverage_v.values())
    val_ev = sum(r['events'] for r in coverage_v.values())
    insufficient = (val_at < guard['validation_at_risk_min']
                    or val_ev < guard['validation_events_min'])
    coverage_doc = dict(config_sha256=digest(cp), quantile_trials=trials, chosen_quantile=q,
        training_scale_nm=scale,
        training_rows=[dict(system=k[0], replica=k[1], at_risk=r['at_risk'], events=r['events'],
                            threshold_nm=thresholds[k]) for k, r in coverage.items()],
        validation_rows=[dict(system=k[0], replica=k[1], at_risk=r['at_risk'], events=r['events'],
                              threshold_nm=thresholds_v[k]) for k, r in coverage_v.items()],
        validation_coverage=dict(at_risk=val_at, events=val_ev, insufficient=bool(insufficient)))
    if insufficient:
        save('coverage', coverage_doc)
        print('Insufficient validation event coverage; no validation scoring', val_at, val_ev,
              flush=True)
        return

    tick = perf_counter()
    valid_rows = []
    for h in cfg['history_lengths']:
        valid_rows.extend(trace(valid, list(valid), full[h], cfg, h))
    timers['validation_trace'] = perf_counter()-tick
    save('coverage', coverage_doc)
    files = [Path(__file__).resolve(), ROOT/'scripts/v2_p4_mdcath_pilot.py',
             ROOT/'scripts/v2_p2_atlas.py', ROOT/'scripts/v2_p3_mdcath_pointer.py',
             ROOT/'scripts/v2_mdcath_parallel.py', ROOT/'prism/data.py',
             ROOT/'prism/v2/dynamics.py', ROOT/'prism/v2/labels.py', ROOT/'prism/v2/taskspec.py',
             ROOT/'prism/v2/operators.py']
    window_rows = [dict(split=split, system=k[0], replica=k[1], start=s, event_lead=l,
                        truth=t.astype(int).tolist())
                   for split, cov in (('train', coverage), ('validation', coverage_v))
                   for k, r in cov.items() for s, (l, t) in r['windows'].items()]
    save('raw', dict(config_sha256=digest(cp), head=subprocess.check_output(
            ['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
        source_sha256={str(p.relative_to(ROOT)): digest(p) for p in files},
        chosen_quantile=q, training_scale_nm=scale,
        validation_coverage=dict(at_risk=val_at, events=val_ev, insufficient=False),
        windows=window_rows, training=train_rows, validation=valid_rows,
        timings_s=timers, elapsed_s=perf_counter()-start, failures=[]))
    print('coverage', trials[-1], 'validation', val_at, val_ev, flush=True)
    print('Raw', digest(DEST/f'{STEM}_raw.json'), timers, flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        import traceback
        if not (DEST/f'{STEM}_failure.json').exists():
            save('failure', dict(traceback=traceback.format_exc()))
        raise