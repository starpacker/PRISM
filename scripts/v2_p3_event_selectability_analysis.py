"""Read-only analysis of the event-level P3 study.

Frozen raw artifact only: no trajectory is read and no label is recomputed.
All primary numbers are protein-macro with a protein-clustered paired bootstrap
(10,000 draws).

The deployable baseline is fixed in advance as the single best Rg-only cell
(history length chosen on the training proteins, subset empty) because the
cohort study already showed that adding context variables has no deployable
gain.  Every selection rule is then scored against that baseline:

* cross-protein transfer - the training argmin over all 44 cells applied to the
  validation proteins;
* within-protein even/odd - choose on even windows, score on odd, and the
  reverse (weak: neighbouring windows of one trajectory share slow modes);
* within-protein cross-replica - choose on the protein's other replicas, score
  on the held-out replica.  This is the test the replica extension makes
  possible: replicas are independent trajectories, so a gain here cannot come
  from shared trajectory state, only from an identifiable per-protein optimum.

Climatology (training at-risk event rate by lead, out-of-fold on train) and
zero-CDF persistence are non-model controls; the per-window oracle is an upper
bound and is never deployable.  A training-fitted CDF rescaling isolates
miscalibration from missing information.
"""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

DEST = Path('/liuyutian/PRISM/results/v2/p3')
STEM = 'mdcath_event_selectability'
SEED = 20261206
RESAMPLES = 10000


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def ranks(x):
    return np.argsort(np.argsort(x))


def spearman(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def build(rows, cells):
    """Rows -> (unique window keys, Brier matrix); requires every cell on every window."""
    pos = {c: j for j, c in enumerate(cells)}
    key_at, keys = {}, []
    for r in rows:
        k = (r['system'], r['replica'], r['start'])
        if k not in key_at:
            key_at[k] = len(keys)
            keys.append(k)
    M = np.full((len(keys), len(cells)), np.nan)
    seen = np.zeros(M.shape, dtype=bool)
    for r in rows:
        i, j = key_at[(r['system'], r['replica'], r['start'])], pos[(r['history'], r['subset'])]
        M[i, j], seen[i, j] = r['brier'], True
    if not seen.all():
        raise ValueError('a cell does not cover every window')
    return keys, M


def owner_of(keys):
    prot = sorted({k[0] for k in keys})
    return prot, np.searchsorted(prot, [k[0] for k in keys])


def macro(keys, values):
    prot, owner = owner_of(keys)
    out = np.zeros((len(prot), values.shape[1]))
    for p in range(len(prot)):
        out[p] = values[owner == p].mean(axis=0)
    return prot, out


def interval(values, draws):
    """Paired bootstrap over proteins.  ``values`` is positive when better."""
    boot = values[draws].mean(axis=1)
    return dict(mean=float(values.mean()), lo=float(np.quantile(boot, .025)),
                hi=float(np.quantile(boot, .975)),
                prob_better=float(np.mean(boot > 0)), proteins=int(len(values)))


def even_odd(keys, M, cells, allowed, base_col):
    """Choose on one window parity, score the other; average the two directions."""
    prot, owner = owner_of(keys)
    parity = np.array([k[2] % 2 for k in keys])
    sel, base = [], []
    for p in range(len(prot)):
        rows = owner == p
        even, odd = rows & (parity == 0), rows & (parity == 1)
        if even.sum() < 2 or odd.sum() < 2:
            continue
        e = min(allowed, key=lambda j: M[even, j].mean())
        o = min(allowed, key=lambda j: M[odd, j].mean())
        sel.append(0.5*(M[odd, e].mean()+M[even, o].mean()))
        base.append(0.5*(M[odd, base_col].mean()+M[even, base_col].mean()))
    return np.array(sel), np.array(base)


def cross_replica(keys, M, cells, allowed, base_col):
    """Select on the protein's other replicas, score on each held-out replica."""
    prot, owner = owner_of(keys)
    rep = np.array([k[1] for k in keys])
    sel, base, chosen = {}, {}, []
    for p in range(len(prot)):
        rows = owner == p
        reps = sorted(set(rep[rows].tolist()))
        if len(reps) < 2:
            continue
        ps, pb = [], []
        for r in reps:
            tr, ho = rows & (rep != r), rows & (rep == r)
            if tr.sum() < 3 or ho.sum() < 1:
                continue
            j = min(allowed, key=lambda c: M[tr, c].mean())
            ps.append(M[ho, j].mean())
            pb.append(M[ho, base_col].mean())
            chosen.append(j)
        if ps:
            sel[p], base[p] = float(np.mean(ps)), float(np.mean(pb))
    keep = sorted(sel)
    counts = (np.bincount(np.asarray(chosen, int), minlength=len(cells)) if chosen
              else np.zeros(len(cells), int))
    return (np.array([sel[p] for p in keep]), np.array([base[p] for p in keep]), counts)


def main():
    src = DEST/f'{STEM}_raw.json'
    raw = json.loads(src.read_bytes())
    cfg = json.loads((DEST/f'{STEM}_config.json').read_bytes())
    hs, lib = cfg['history_lengths'], cfg['library']
    cells = [(h, i) for h in hs for i in range(len(lib))]
    label = [f'H{h}:' + ('+'.join(map(str, lib[i])) if lib[i] else 'none') for h, i in cells]
    zero = [j for j, (_, i) in enumerate(cells) if not lib[i]]
    singles = [j for j, (_, i) in enumerate(cells) if len(lib[i]) == 1]
    pairs = [j for j, (_, i) in enumerate(cells) if len(lib[i]) == 2]
    context = singles+pairs
    fold = cfg['fold_of']
    truth = {(w['split'], w['system'], w['replica'], w['start']): np.asarray(w['truth'], bool)
             for w in raw['windows']}
    out = dict(source_sha256=digest(src), config_sha256=digest(DEST/f'{STEM}_config.json'),
               analysis_source_sha256=digest(Path(__file__).resolve()), seed=SEED,
               resamples=RESAMPLES, cells=label, per_task={})

    for q in (0, 1):
        mats, tr_means = {}, {}
        for split, name in (('train', 'training'), ('validation', 'validation')):
            keys, M = build([r for r in raw[name] if r['task'] == q], cells)
            prot, P = macro(keys, M)
            mats[split] = (keys, M, prot, P)
            tr_means[split] = P.mean(axis=0)
        base_col = min(zero, key=lambda j: tr_means['train'][j])
        # Deployable calibration: one scalar fitted on every training window, applied unchanged.
        calib_train = np.stack([np.asarray(r['cdf'], float) for r in raw['training']
                                if r['task'] == q and (r['history'], r['subset']) == cells[base_col]])
        calib_truth = np.stack([truth[('train', r['system'], r['replica'], r['start'])]
                                for r in raw['training'] if r['task'] == q
                                and (r['history'], r['subset']) == cells[base_col]]).astype(float)
        alpha_full = float((calib_train*calib_truth).sum()/max((calib_train**2).sum(), 1e-12))
        peel_full = [(calib_train[:, l]*calib_truth[:, l]).sum()/max((calib_train[:, l]**2).sum(), 1e-12)
                     for l in range(calib_train.shape[1])]
        per = dict(baseline=dict(cell=label[base_col], chosen_on='training protein-macro Brier '
                                 'over the four Rg-only cells'))
        for split, name in (('train', 'training'), ('validation', 'validation')):
            keys, M, prot, P = mats[split]
            draws = np.random.default_rng([SEED, q, 0 if split == 'train' else 1]).integers(
                0, len(prot), (RESAMPLES, len(prot)))
            T = np.stack([truth[(split, *k)] for k in keys])
            if split == 'train':
                own = np.array([fold[k[0]] for k in keys])
                clim = np.empty(len(keys))
                for f in sorted(set(own.tolist())):
                    rate = np.stack([truth[('train', *k)] for k in keys
                                     if fold[k[0]] != f]).mean(0)
                    clim[own == f] = ((rate-T[own == f])**2).mean(axis=1)
            else:
                rate = np.stack([v for k, v in truth.items() if k[0] == 'train']).mean(0)
                clim = ((rate-T)**2).mean(axis=1)
            _, C = macro(keys, np.column_stack((clim, T.mean(axis=1))))
            # History contrasts at fixed (empty) variables, relative to H1 and to the baseline.
            hist = {}
            for h in hs:
                j = cells.index((h, 0))
                hist[str(h)] = dict(
                    brier=float(P[:, j].mean()),
                    gain_vs_H1=interval(P[:, cells.index((hs[0], 0))]-P[:, j], draws),
                    gain_vs_baseline=interval(P[:, base_col]-P[:, j], draws))
            ctx = {}
            for h in hs:
                t = cells.index((h, 0))
                js = [j for j in context if cells[j][0] == h]
                js_s = [j for j in singles if cells[j][0] == h]
                js_p = [j for j in pairs if cells[j][0] == h]
                best_ctx = min(js, key=lambda j: P[:, j].mean())
                ctx[str(h)] = dict(
                    target_brier=float(P[:, t].mean()),
                    singles_minus_target=interval(P[:, t]-P[:, js_s].mean(axis=1), draws),
                    pairs_minus_target=interval(P[:, t]-P[:, js_p].mean(axis=1), draws),
                    best_context=label[best_ctx], best_context_brier=float(P[:, best_ctx].mean()),
                    best_context_gain_vs_target=float(P[:, t].mean()-P[:, best_ctx].mean()),
                    context_oracle_gain=float(P[:, t].mean()-P[:, js].min(axis=1).mean()))
            # Selection rules, all scored against the fixed deployable baseline.
            sel_eo, base_eo = even_odd(keys, M, cells, list(range(len(cells))), base_col)
            eo_draws = np.random.default_rng([SEED, q, 3]).integers(0, len(sel_eo), (RESAMPLES, len(sel_eo)))
            sel_cr, base_cr, chosen = cross_replica(keys, M, cells, list(range(len(cells))), base_col)
            cr_draws = np.random.default_rng([SEED, q, 4]).integers(0, len(sel_cr), (RESAMPLES, len(sel_cr)))
            sel_ch, base_ch = even_odd(keys, M, cells, zero, base_col)
            sel_crh, base_crh, _ = cross_replica(keys, M, cells, zero, base_col)
            sel_ctx, base_ctx, _ = cross_replica(
                keys, M, cells, [j for j in context if cells[j][0] == cells[base_col][0]], base_col)
            # Calibration: training-fitted scalar and per-lead rescaling of the baseline CDF.
            cdf = {}
            for r in raw[name]:
                if r['task'] == q and (r['history'], r['subset']) == cells[base_col]:
                    cdf[(r['system'], r['replica'], r['start'])] = np.asarray(r['cdf'], float)
            Ct = np.stack([cdf[k] for k in keys])
            Tt = T.astype(float)
            if split == 'train':
                # Out-of-fold scalars: fit on the four other folds, apply to the held fold.
                own = np.array([fold[k[0]] for k in keys])
                alpha = np.empty(len(keys))
                peel = np.empty((len(keys), Ct.shape[1]))
                for f in sorted(set(own.tolist())):
                    tr = own != f
                    alpha[own == f] = (Ct[tr]*Tt[tr]).sum()/max((Ct[tr]**2).sum(), 1e-12)
                    for l in range(Ct.shape[1]):
                        peel[own == f, l] = ((Ct[tr, l]*Tt[tr, l]).sum()
                                             / max((Ct[tr, l]**2).sum(), 1e-12))
            else:
                alpha = np.full(len(keys), alpha_full)
                peel = np.tile(peel_full, (len(keys), 1))
            brier_scaled = ((alpha[:, None]*Ct-Tt)**2).mean(axis=1)
            brier_peel = ((peel*Ct-Tt)**2).mean(axis=1)
            _, scal = macro(keys, np.column_stack((brier_scaled, brier_peel)))
            # Diagnostic only: scalars refit on the scored split itself, to separate a
            # genuine miscalibration from protein-mix (macro vs pooled) effects.
            a_in = float((Ct*Tt).sum()/max((Ct**2).sum(), 1e-12))
            grid = np.linspace(0.3, 1.3, 101)
            vals = [float(macro(keys, ((g*Ct-Tt)**2).mean(axis=1)[:, None])[1].mean())
                    for g in grid]
            owner = owner_of(keys)[1]
            per_protein_alpha = [
                float((Ct[owner == p]*Tt[owner == p]).sum()
                      / max((Ct[owner == p]**2).sum(), 1e-12)) for p in range(len(prot))]
            raw_win = ((Ct-Tt)**2).mean(axis=1)
            scaled_win = ((alpha[:, None]*Ct-Tt)**2).mean(axis=1)
            _, delta_protein = macro(keys, raw_win[:, None])
            _, delta_scaled = macro(keys, scaled_win[:, None])
            protein_delta = delta_protein[:, 0]-delta_scaled[:, 0]
            per[split] = dict(
                proteins=len(prot), replicas=len({(k[0], k[1]) for k in keys}), windows=len(keys),
                events=dict(events=int(T[:, -1].sum()),
                            proteins_with_event=int(sum(
                                1 for p in range(len(prot))
                                if T[owner_of(keys)[1] == p, -1].any())),
                            window_rate=float(T[:, -1].mean()),
                            protein_rate_quantiles=np.round(np.quantile(
                                [T[owner_of(keys)[1] == p, -1].mean() for p in range(len(prot))],
                                [.25, .5, .75]), 4).tolist()),
                controls=dict(climatology=float(C[:, 0].mean()), persistence=float(C[:, 1].mean())),
                history=hist, context=ctx,
                oracle=dict(
                    per_window_gain=float((M[:, base_col]-M.min(axis=1)).mean()),
                    per_protein_gain=float((P[:, base_col]-P.min(axis=1)).mean()),
                    per_protein_share=float((P[:, base_col]-P.min(axis=1)).mean()
                                            / P[:, base_col].mean()),
                    proteins_beaten=int((P.min(axis=1) < P[:, base_col]).sum()),
                    history_only_gain=float((P[:, base_col]-P[:, zero].min(axis=1)).mean()),
                    history_only_share=float((P[:, base_col]-P[:, zero].min(axis=1)).mean()
                                             / P[:, base_col].mean()),
                    context_added_gain=float(P[:, zero].min(axis=1).mean()-P.min(axis=1).mean())),
                selectability=dict(
                    even_odd_all_cells=interval(base_eo-sel_eo, eo_draws),
                    cross_replica_all_cells=interval(base_cr-sel_cr, cr_draws),
                    even_odd_history_only=interval(base_eo-sel_ch, eo_draws[:len(sel_ch)]),
                    cross_replica_history_only=interval(base_crh-sel_crh, cr_draws[:len(sel_crh)]),
                    cross_replica_context_at_baseline_H=interval(base_ctx-sel_ctx,
                                                                 cr_draws[:len(sel_ctx)]),
                    chosen_cells_in_cross_replica={label[j]: int(n) for j, n in
                                                   enumerate(chosen) if n},
                    share_chosen_empty=float(chosen[zero].sum()/max(chosen.sum(), 1))),
                calibration=dict(
                    alpha_applied=(float(alpha_full) if split == 'validation' else None),
                    per_lead_alpha_applied=(np.round(peel_full, 4).tolist()
                                            if split == 'validation' else None),
                    raw_brier=float(P[:, base_col].mean()),
                    scaled_brier=float(scal[:, 0].mean()),
                    per_lead_scaled_brier=float(scal[:, 1].mean()),
                    pooled_raw_brier=float(((Ct-Tt)**2).mean()),
                    pooled_alpha_insample=a_in,
                    pooled_brier_at_alpha_insample=float(((a_in*Ct-Tt)**2).mean()),
                    macro_alpha_insample=float(grid[int(np.argmin(vals))]),
                    macro_brier_at_alpha_insample=float(min(vals)),
                    per_protein_alpha_quantiles=np.round(np.quantile(
                        per_protein_alpha, [.1, .25, .5, .75, .9]), 3).tolist(),
                    protein_delta_quantiles=np.round(np.quantile(
                        protein_delta, [.1, .25, .5, .75, .9]), 5).tolist(),
                    proteins_helped_by_scaling=int((protein_delta > 0).sum()),
                    observed_rate=np.round(T.mean(axis=0), 4).tolist(),
                    mean_cdf=np.round(Ct.mean(axis=0), 4).tolist()))
        ak = [r for r in raw['training'] if r['task'] == q]
        vk = [r for r in raw['validation'] if r['task'] == q]
        a_mean = tr_means['train']
        b_mean = tr_means['validation']
        perm = np.random.default_rng([SEED, q, 2])
        cx = [j for j in context if cells[j][0] == hs[-1]]
        null_all = np.array([abs(spearman(a_mean[perm.permutation(len(a_mean))], b_mean))
                             for _ in range(10000)])
        null_ctx = np.array([abs(spearman(a_mean[cx][perm.permutation(len(cx))], b_mean[cx]))
                             for _ in range(10000)])
        argmin = int(np.argmin(a_mean))
        per['transfer'] = dict(
            all_cells=dict(spearman=spearman(a_mean, b_mean),
                           null_abs_95=float(np.quantile(null_all, .95)),
                           p=float(np.mean(null_all >= abs(spearman(a_mean, b_mean))))),
            context_at_longest=dict(spearman=spearman(a_mean[cx], b_mean[cx]),
                                    null_abs_95=float(np.quantile(null_ctx, .95)),
                                    p=float(np.mean(null_ctx >= abs(spearman(a_mean[cx], b_mean[cx]))))),
            train_argmin=label[argmin], train_argmin_is_baseline=bool(argmin == base_col),
            validation_brier_argmin=float(b_mean[argmin]),
            validation_brier_baseline=float(b_mean[base_col]),
            gain=float(b_mean[base_col]-b_mean[argmin]),
            validation_gain_vs_H1=float(b_mean[cells.index((hs[0], 0))]-b_mean[argmin]))
        out['per_task'][str(q)] = per

    with (DEST/f'{STEM}_analysis.json').open('x') as f:
        json.dump(out, f, allow_nan=False, indent=1)

    for q, per in out['per_task'].items():
        print('task', q, '| baseline', per['baseline']['cell'])
        for split in ('train', 'validation'):
            s = per[split]
            print(f"  {split}: {s['proteins']} proteins, {s['replicas']} replicas, {s['windows']} "
                  f"windows, {s['events']['events']} events in {s['events']['proteins_with_event']} "
                  f"proteins, window rate {s['events']['window_rate']:.3f}")
            print(f"   controls climatology {s['controls']['climatology']:.5f} "
                  f"persistence {s['controls']['persistence']:.5f}")
            print('   Rg-only by H', {str(h): round(v['brier'], 5) for h, v in s['history'].items()})
            for h in hs:
                g = s['history'][str(h)]['gain_vs_H1']
                print(f"   H{h} vs H1 {g['mean']:+.5f} [{g['lo']:+.5f},{g['hi']:+.5f}] "
                      f"P {g['prob_better']:.3f} | vs baseline "
                      f"{s['history'][str(h)]['gain_vs_baseline']['mean']:+.5f}")
            for h in hs:
                c = s['context'][str(h)]
                print(f"   H{h} ctx singles {c['singles_minus_target']['mean']:+.5f} "
                      f"[{c['singles_minus_target']['lo']:+.5f},{c['singles_minus_target']['hi']:+.5f}] "
                      f"pairs {c['pairs_minus_target']['mean']:+.5f} "
                      f"[{c['pairs_minus_target']['lo']:+.5f},{c['pairs_minus_target']['hi']:+.5f}] "
                      f"oracle {c['context_oracle_gain']:+.5f} best {c['best_context']}")
            print('   oracle window {:.5f} protein {:.5f} share {:.3f} beaten {}/{}'.format(
                s['oracle']['per_window_gain'], s['oracle']['per_protein_gain'],
                s['oracle']['per_protein_share'], s['oracle']['proteins_beaten'], s['proteins']))
            for k, v in s['selectability'].items():
                if isinstance(v, dict) and 'mean' in v:
                    print(f"   select {k}: {v['mean']:+.5f} [{v['lo']:+.5f},{v['hi']:+.5f}] "
                          f"P {v['prob_better']:.3f} n {v['proteins']}")
                elif isinstance(v, dict):
                    print(f"   select {k}: {v}")
                else:
                    print(f"   select {k}: {v:+.5f}")
            c = s['calibration']
            print(f"   calibration alpha {c['alpha_applied']} raw {c['raw_brier']:.5f} "
                  f"scaled {c['scaled_brier']:.5f} per-lead {c['per_lead_scaled_brier']:.5f}")
            print(f"    pooled raw {c['pooled_raw_brier']:.5f} alpha* {c['pooled_alpha_insample']:.3f} "
                  f"-> {c['pooled_brier_at_alpha_insample']:.5f} | macro alpha* "
                  f"{c['macro_alpha_insample']:.2f} -> {c['macro_brier_at_alpha_insample']:.5f}")
            print(f"    per-protein alpha {c['per_protein_alpha_quantiles']} delta {c['protein_delta_quantiles']} "
                  f"helped {c['proteins_helped_by_scaling']}/{s['proteins']}")
            print('    observed rate', c['observed_rate'])
            print('    mean cdf     ', c['mean_cdf'])
        print('  transfer', per['transfer'])
    print('analysis', digest(DEST/f'{STEM}_analysis.json'))


if __name__ == '__main__':
    main()