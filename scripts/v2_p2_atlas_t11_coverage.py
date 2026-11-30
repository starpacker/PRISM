"""Read-only event coverage audit on a new, frozen ATLAS development cohort."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib

import numpy as np

from prism.v2 import atlas
from prism.v2.labels import label_future
from prism.v2.operators import compile_mapping
from prism.v2.taskspec import parse_task

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/v2/p2'
PREFIX = OUT / 'atlas_t11_expanded_dev'
PARENT = 'f5bf11033b6e19dd945d9efefb144e07e847d748241c62a01e28205702a4ae55'
PARENT_COVERAGE = 'b40339a5a2415cb2d18bcc9ea0be191cbef83522d938965bfc96b9c91b25be89'
SEED = 20261127
N_SYSTEMS = 48


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write('\n')


def freeze():
    parent_path = OUT / 'atlas_t11_dev_config.json'
    coverage_path = OUT / 'atlas_t11_dev_coverage.json'
    split_path = ROOT / 'data/splits/global_canonical.json'
    inventory_path = ROOT / 'results/v2/p0/dataset_inventory.json'
    if digest(parent_path) != PARENT or digest(coverage_path) != PARENT_COVERAGE:
        raise ValueError('T11 parent artifacts changed')
    base = json.loads(parent_path.read_bytes())
    if digest(split_path) != base['canonical_split_sha256']:
        raise ValueError('canonical split changed')
    split = {r['system']: r for r in json.loads(split_path.read_bytes())['systems'] if r['dataset']=='ATLAS'}
    inventory = json.loads(inventory_path.read_bytes())
    excluded = {split[s]['cluster'] for track in base['cohort'].values() for s in track['systems']}
    by_cluster = {}
    for item in sorted(inventory['systems']['ATLAS'], key=lambda r: r['system']):
        system = item['system']
        row = split.get(system)
        if not row or row['split'] != 'validation' or row['cluster'] in excluded:
            continue
        if not 60 <= row['n_residues'] <= 150 or item['error'] or len(item['files']) != 3:
            continue
        if any(f['error'] or f['n_frames'] != 10001 or f['dt_ps'] != 10.0 for f in item['files']):
            continue
        by_cluster.setdefault(row['cluster'], row)
    candidates = list(by_cluster.values())
    if len(candidates) < N_SYSTEMS:
        raise ValueError(f'only {len(candidates)} eligible clusters')
    # Hash ranking is deterministic across NumPy versions and independent of labels.
    candidates.sort(key=lambda r: sha256(f'{SEED}:{r["cluster"]}'.encode()).hexdigest())
    return dict(task='T11', scope='new unseen validation clusters only; coverage, no model fitting',
        canonical_split_sha256=base['canonical_split_sha256'], inventory_sha256=digest(inventory_path),
        parent_config_sha256=PARENT, parent_coverage_sha256=PARENT_COVERAGE, seed=SEED,
        candidate_clusters=len(candidates), replica=1, cohort=candidates[:N_SYSTEMS],
        selection='60–150 residues, three complete inventoried replicas, canonical validation fold, exclude pilot clusters; lexicographic representative then seeded hash rank',
        protocol={k:base[k] for k in ('stride_ns','history_ns','history_frames','horizon_ns','horizon_frames',
                                      'evaluation_window_step_frames','threshold')},
        training_quantile_nm=json.loads(coverage_path.read_bytes())['training_quantile_nm'])


def audit(c):
    dataset = tomllib.loads((ROOT / 'configs/local.toml').read_text())['paths']['atlas']
    protocol = c['protocol']
    grid, h, horizon = (protocol[k] for k in ('stride_ns','history_frames','horizon_frames'))
    rg_node = {'op':'gyration'}
    mapping = compile_mapping({'variables':[{'id':'rg','node':rg_node}]})
    rows, failures = [], []
    for item in c['cohort']:
        tick = perf_counter()
        system = item['system']
        try:
            replica, = atlas.discover(dataset, [system], (c['replica'],))
            stride = round(grid / replica.dt_ns)
            if stride < 1 or not np.isclose(stride * replica.dt_ns, grid, rtol=0, atol=1e-8):
                raise ValueError('incompatible sampling grid')
            # Preserve original window starts, but only load the label frames plus last initial frame.
            n = len(range(0, replica.n_frames, stride))
            starts = list(range(h-1, n-horizon, protocol['evaluation_window_step_frames']))
            frames = (np.asarray(starts)[:,None] + np.arange(horizon+1)).ravel() * stride
            structure = atlas.build_structure(replica, frames)
            n_ca = int(np.count_nonzero(structure.atom_name == 'CA'))
            rg = mapping.project(structure)[:,0].reshape(-1,horizon+1)
            if n_ca < 1 or not np.isfinite(rg).all():
                raise ValueError('invalid topology or Rg')
            threshold = c['training_quantile_nm'] * n_ca ** (1/3)
            task = parse_task(dict(id='T11', observable=rg_node, prediction=dict(type='first_passage',
                threshold=threshold, direction=protocol['threshold']['direction'],
                dwell_ns=protocol['threshold']['dwell_ns'], unit='nm', horizon_ns=protocol['horizon_ns']),
                protocol=dict(stride_ns=grid, observed_history_ns=protocol['history_ns'])))
            if task.horizon_frames != horizon or task.protocol.history_frames != h or task.dwell_frames != 2:
                raise ValueError('task time grid mismatch')
            labels = []
            for start, values in zip(starts, rg, strict=True):
                if values[0] <= threshold:
                    label = label_future(task, values, 0)
                    labels.append(dict(start_grid_frame=start, event=label.event,
                                       event_time_ns=label.event_time_ns, censored=label.censored))
            rows.append(dict(system=system, cluster=item['cluster'], replica=c['replica'], n_ca=n_ca,
                threshold_nm=threshold, task_hash=task.hash, windows=len(starts), at_risk=len(labels),
                events=sum(x['event'] for x in labels), labels=labels, seconds=perf_counter()-tick))
        except Exception as exc:
            failures.append(dict(system=system, error=type(exc).__name__, detail=str(exc), seconds=perf_counter()-tick))
    return rows, failures


def main():
    path = PREFIX.with_name(PREFIX.name + '_config.json')
    raw = PREFIX.with_name(PREFIX.name + '_coverage.json')
    if raw.exists():
        raise FileExistsError(raw)
    c = freeze()
    if path.exists():
        if json.loads(path.read_bytes()) != c:
            raise ValueError('existing cohort differs from freeze')
    else:
        write(path,c)
    print('Frozen cohort:',len(c['cohort']),digest(path),flush=True)
    start = perf_counter()
    rows, failures = audit(c)
    totals = dict(systems=len(rows), risk_systems=sum(r['at_risk']>0 for r in rows),
        event_systems=sum(r['events']>0 for r in rows), **{k:sum(r[k] for r in rows)
        for k in ('windows','at_risk','events')})
    files = [Path(__file__).resolve(), ROOT/'prism/data.py', *sorted((ROOT/'prism/v2').glob('*.py'))]
    write(raw, dict(config_sha256=digest(path), head=subprocess.check_output(['git','-C',str(ROOT),
        'rev-parse','HEAD'],text=True).strip(), source_sha256={str(p.relative_to(ROOT)):digest(p) for p in files},
        rows=rows, failures=failures, totals=totals, seconds=perf_counter()-start))
    print(totals, 'failures', len(failures),digest(raw),flush=True)
    if failures:
        raise RuntimeError('coverage audit incomplete; see saved failures')


if __name__ == '__main__':
    main()
