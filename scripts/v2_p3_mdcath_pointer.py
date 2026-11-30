"""Cross-fitted search traces for a bounded mdCATH pointer/STOP proposer pilot."""
import itertools
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch
from torch import nn

from v2_p4_mdcath_pilot import ROOT, TokenDynamics, crps, digest, fit_arrays, generate, load, path

DEST = ROOT/'results/v2/p3'
STEM = 'mdcath_pointer_dev'
LIBRARY = [()] + [(i,) for i in range(4)] + list(itertools.combinations(range(4),2))
BASE = '4a727f31beaf54eacb632bc80f1f12730e5895e4116d2a2529b7cf89c4cdc5bf'
CONFIG = dict(parent_config_sha256=BASE, seed=20261129, temperature=320, history=4, horizon=10,
              samples=32, width=32, epochs=150, learning_rate=.003, weight_decay=1e-3, beam=4,
              library=[list(s) for s in LIBRARY], training_trace_spacing_frames=9,
              trace='leave-one-training-protein-out dynamics; every allowed subset scored on the held-out protein',
              evaluation='parent validation proteins only, parent 27-frame window spacing; no P4 test trajectories',
              selector_observation='static candidate geometry plus mean/std/change of the last four initial frames',
              controls='target-only, training-trace task-wise fixed, task swap, zero-history side-channel, '
                       'greedy vs beam, per-window oracle upper bound (not deployable)')


def save(part, obj):
    with (DEST/f'{STEM}_{part}.json').open('x') as f:
        json.dump(obj, f, allow_nan=False, separators=(',', ':'))


def assemble(values, metadata, cohort):
    result = {}
    for item in cohort:
        s, n = item['system'], item['n_residues']
        result[s] = []
        for q in (0, 1):
            v = values[s]
            series = np.column_stack((v[q, 'target'], v[q, 'fixed'][:, 1:], v[q, 'random'][:, 1:]))
            pairs = np.asarray([metadata[s][f'target_only_var:{q}']['pairs_in_ca_order'][0]] +
                [p for a in ('fixed', 'random') for p in metadata[s][f'{a}_single:{q}']['pairs_in_ca_order'][1:]])
            graph = (pairs[:, None, :, None] == pairs[None, :, None, :]).any(axis=(2, 3)).astype(float)
            graph /= graph.sum(axis=1, keepdims=True)
            result[s].append((series, pairs/(n-1), graph))
    return result


def fit(proteins, systems, c):
    h = CONFIG['history']
    return {(q, i): TokenDynamics.fit(*fit_arrays([proteins[s][q][0][:, [0, *[v+1 for v in subset]]]
                                                   for s in systems], h), ridge=c['ridge'])
            for q, i, subset in ((q, i, s) for q in range(2) for i, s in enumerate(LIBRARY))}


def trace(proteins, systems, models, c, spacing):
    rows = []
    h, L, members = (CONFIG[k] for k in ('history', 'horizon', 'samples'))
    for s in systems:
        for q, (series, pairs, graph) in enumerate(proteins[s]):
            for j in range(c['observations_ns'], len(series)-L, spacing):
                initial = series[j-h+1:j+1].copy()
                features = np.column_stack((pairs, initial.mean(axis=0), initial.std(axis=0),
                                            initial[-1]-initial[0], np.ones(len(pairs))))
                scores = []
                for i, subset in enumerate(LIBRARY):
                    paths = generate(models[q, i], initial[:, [0, *[v+1 for v in subset]]], L, members,
                                     np.random.SeedSequence([CONFIG['seed'], q, j]))[:, :, 0]
                    scores.append(float(crps(paths, series[j+1:j+1+L, 0]).mean()))
                rows.append(dict(system=s, task=q, start=j, features=features.tolist(),
                                 graph=graph.tolist(), scores=scores))
    return rows


def pack(rows):
    return (torch.tensor([r['features'] for r in rows], dtype=torch.float32),
            torch.tensor([r['graph'] for r in rows], dtype=torch.float32),
            torch.tensor([r['task'] for r in rows]), torch.tensor([r['scores'] for r in rows], dtype=torch.float32))


class Pointer(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.node = nn.Sequential(nn.Linear(6, w), nn.Tanh())
        self.mixer = nn.Sequential(nn.Linear(w*2, w), nn.Tanh())
        self.task = nn.Embedding(2, w)
        self.query = nn.Sequential(nn.Linear(w*3+1, w), nn.Tanh())
        self.key = nn.Linear(w, w)
        self.stop = nn.Linear(w, 1)
        self.utility = nn.Sequential(nn.Linear(w, w), nn.Tanh(), nn.Linear(w, 1))

    def encode(self, x, graph, q):
        z = self.node(x)
        return self.mixer(torch.cat((z, graph @ z), dim=-1)), self.task(q)

    def step(self, z, task, state):
        selected = z[:, [j+1 for j in state]].sum(dim=1) if state else torch.zeros_like(task)
        count = z.new_full((len(z), 1), float(len(state)))
        query = self.query(torch.cat((z[:, 0], task, selected, count), dim=-1))
        logits = (self.key(z[:, 1:])*query[:, None]).sum(dim=-1)/query.shape[-1]**.5
        valid = torch.tensor([i not in state and len(state) < 2 for i in range(4)], device=z.device)
        return torch.cat((logits.masked_fill(~valid, -torch.inf), self.stop(query)), dim=1), self.utility(query)[:, 0]


def train(model, data, target):
    x, g, q, y = data
    center, scale = y.mean(), y.std().clamp_min(.001)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'])
    losses = []
    for _ in range(CONFIG['epochs']):
        z, t = model.encode(x, g, q)
        loss = 0.
        for i, state in enumerate(LIBRARY):
            logits, utility = model.step(z, t, state)
            # The supervised action is the best terminal subset reachable from this state.
            actions, values = [4], [y[:, i]]
            for a in range(4):
                if a in state or len(state) >= 2:
                    continue
                required = set((*state, a))
                actions.append(a)
                values.append(y[:, [j for j, s in enumerate(LIBRARY) if required.issubset(s)]].min(dim=1).values)
            best = torch.tensor(actions)[torch.stack(values, dim=1).argmin(dim=1)]
            loss = loss + nn.functional.cross_entropy(logits, best) + \
                nn.functional.smooth_l1_loss(utility, (y[:, i]-center)/scale)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()/len(LIBRARY)))
    return losses


@torch.no_grad()
def logits_and_utility(model, data, swap=False, blind_history=False):
    x, g, q, _ = data
    if blind_history:
        x = x.clone()
        x[:, :, 2:5] = 0.
    z, t = model.encode(x, g, 1-q if swap else q)
    steps = {state: model.step(z, t, state) for state in LIBRARY}
    return ({s: torch.log_softmax(v[0], dim=1).tolist() for s, v in steps.items()},
            {s: v[1].tolist() for s, v in steps.items()})


def choose(logp, utility, beam, mode='map'):
    outputs = [None]*len(utility[LIBRARY[0]])
    for i in range(len(outputs)):
        if mode == 'utility':
            outputs[i] = min(range(len(LIBRARY)),
                             key=lambda j: (utility[LIBRARY[j]][i], len(LIBRARY[j]), LIBRARY[j]))
            continue
        finals = {}
        beams = {(): 0.}
        for _ in range(3):
            upcoming = {}
            for state, acc in beams.items():
                votes = logp[state][i]
                # Stop value of every reached state; additions must respect the two-variable cap.
                finals[state] = acc+votes[4]
                for a in range(4):
                    if a in state or len(state) >= 2:
                        continue
                    nxt = tuple(sorted((*state, a)))
                    upcoming[nxt] = max(upcoming.get(nxt, -np.inf), acc+votes[a])
            beams = dict(sorted(upcoming.items(), key=lambda kv: -kv[1])[:beam])
            if not beams:
                break
        outputs[i] = LIBRARY.index(max(finals, key=lambda s: (finals[s], -len(s), s)))
    return outputs


def summarize(rows, ids, cfg):
    vals = np.array([r['scores'][i] for r, i in zip(rows, ids, strict=True)])
    oracle = np.array([min(r['scores']) for r in rows])
    protein = {s: float(np.mean([v for v, r in zip(vals, rows, strict=True) if r['system'] == s]))
               for s in dict.fromkeys(r['system'] for r in rows)}
    dims = [1+len(LIBRARY[i]) for i in ids]
    return dict(crps=float(np.mean(list(protein.values()))), protein_crps=protein,
                task_crps={str(q): float(np.mean([v for v, r in zip(vals, rows, strict=True) if r['task'] == q]))
                           for q in (0, 1)},
                mean_history_scalars=float(np.mean(dims))*cfg['history'],
                target_only_fraction=float(np.mean([i == 0 for i in ids])),
                regret_vs_oracle_nm=float(np.mean(vals-oracle)),
                oracle_agreement=float(np.mean([r['scores'][i] == min(r['scores'])
                                                for r, i in zip(rows, ids, strict=True)])))


def main():
    torch.set_num_threads(1)
    torch.manual_seed(CONFIG['seed'])
    start = perf_counter()
    if digest(path('config')) != BASE:
        raise ValueError('parent configuration changed')
    c = json.loads(path('config').read_bytes())
    if digest(ROOT/'data/splits/global_canonical.json') != c['canonical_split_sha256']:
        raise ValueError('canonical split changed')
    config_path = DEST/f'{STEM}_config.json'
    if (DEST/f'{STEM}_raw.json').exists():
        raise FileExistsError(STEM)
    if config_path.exists():
        if json.loads(config_path.read_bytes()) != CONFIG:
            raise ValueError('frozen configuration differs')
    else:
        save('config', CONFIG)
    timers, tick = {}, perf_counter()
    values, metadata, _ = load(c['cohort']['train'], 320, c)
    tr = assemble(values, metadata, c['cohort']['train'])
    timers['training_projection'] = perf_counter()-tick
    rows, tick = [], perf_counter()
    trace_spacing = CONFIG['training_trace_spacing_frames']
    for held in tr:
        models = fit(tr, [s for s in tr if s != held], c)
        rows.extend(trace(tr, [held], models, c, trace_spacing))
    timers['cross_fitted_trace'] = perf_counter()-tick
    del values, metadata
    training = pack(rows)
    model = Pointer(CONFIG['width'])
    tick = perf_counter()
    losses = train(model, training, None)
    timers['proposer_fit'] = perf_counter()-tick
    fixed = [int(training[3][training[2] == q].mean(0).argmin()) for q in (0, 1)]
    tick = perf_counter()
    models = fit(tr, list(tr), c)
    timers['evaluation_dynamics_fit'] = perf_counter()-tick
    tick = perf_counter()
    values, metadata, _ = load(c['cohort']['validation'], 320, c)
    va = assemble(values, metadata, c['cohort']['validation'])
    timers['validation_projection'] = perf_counter()-tick
    tick = perf_counter()
    evaluation = trace(va, list(va), models, c, c['eval_spacing_frames'])
    timers['evaluation_library_rollout'] = perf_counter()-tick
    held = pack(evaluation)
    chosen = {'target_only': [0]*len(evaluation), 'train_fixed': [fixed[r['task']] for r in evaluation],
              'per_window_oracle': [int(np.argmin(r['scores'])) for r in evaluation]}
    for arm, beam, swap, blind, mode in [('greedy_map', 1, False, False, 'map'),
                                         ('beam_map', CONFIG['beam'], False, False, 'map'),
                                         ('utility_argmin', CONFIG['beam'], False, False, 'utility'),
                                         ('task_swap', CONFIG['beam'], True, False, 'map'),
                                         ('zero_history', CONFIG['beam'], False, True, 'map')]:
        tick = perf_counter()
        chosen[arm] = choose(*logits_and_utility(model, held, swap, blind), beam=beam, mode=mode)
        timers[arm+'_proposal'] = perf_counter()-tick
    summary = {arm: summarize(evaluation, ids, CONFIG) for arm, ids in chosen.items()}
    files = [Path(__file__).resolve(), ROOT/'scripts/v2_p4_mdcath_pilot.py', ROOT/'scripts/v2_p2_atlas.py',
             ROOT/'scripts/v2_mdcath_parallel.py', ROOT/'prism/data.py', ROOT/'prism/v2/dynamics.py',
             ROOT/'prism/v2/operators.py']
    save('raw', dict(config_sha256=digest(config_path), head=subprocess.check_output(
            ['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
        source_sha256={str(p.relative_to(ROOT)): digest(p) for p in files}, training=rows,
        evaluation=evaluation, choices=chosen, train_fixed_subset=fixed, losses=losses,
        weights={k: v.tolist() for k, v in model.state_dict().items()}, summary=summary,
        timings_s=timers, elapsed_s=perf_counter()-start, failures=[]))
    for arm, s in summary.items():
        print(arm, round(s['crps'], 5), round(s['regret_vs_oracle_nm'], 5), s['mean_history_scalars'], flush=True)
    print('Raw', digest(DEST/f'{STEM}_raw.json'), timers, flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        import traceback
        if not (DEST/f'{STEM}_failure.json').exists():
            save('failure', dict(traceback=traceback.format_exc()))
        raise