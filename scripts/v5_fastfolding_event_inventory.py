"""Static preflight for Goal 4.1; deliberately never reads coordinate arrays.

This is not an event-coverage audit. Cache file hashes establish identity, not
physical time, topology correspondence, or continuity. No source is modified.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import time


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    start, cpu = time.perf_counter(), time.process_time()
    provenance = Path('results/v5/fastfolding_audit_v1.json')
    records = json.loads(provenance.read_text())
    rows = []
    for name, old in sorted(records.items()):
        cache = Path('data/derived/fastfolding_ca') / (name + '.npy')
        source = Path(old['source'])
        actual = digest(cache) if cache.exists() else None
        rows.append(dict(trajectory=name, protein_name=name.split('-')[0],
                         source=str(source), source_exists=source.is_dir(),
                         cache=str(cache), cache_bytes=cache.stat().st_size if cache.exists() else None,
                         cache_sha256=actual, recorded_sha256=old['npy_sha256'],
                         cache_hash_matches=actual == old['npy_sha256'],
                         recorded_frames=old['n_frames'], recorded_residues=old['n_residues'],
                         recorded_missing_frames=old['n_missing'],
                         integrity_status='PENDING_COORDINATE_AND_INDEX_AUDIT',
                         physical_clock_status='UNVERIFIED_PER_SOURCE',
                         verified_duration_ps=None, transition_counts=None,
                         coverage_status='NOT_SCORED',
                         reason='Uniform 200 ps cache-script assertion is not per-source clock evidence'))
    result = dict(stage='STATIC_PREFLIGHT_ONLY',
                  code_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  script_sha256=digest(Path(__file__)), provenance_sha256=digest(provenance),
                  seed=None, deterministic=True, coordinate_arrays_opened=False,
                  confirmation_outcomes_opened=False, transformations=[], downloaded_bytes=0,
                  gpu_hours=0, training_cost=0, trajectories=rows,
                  wall_seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu)
    dest = Path('results/v5/fastfolding_events/inventory_preflight_v1.json')
    dest.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('stage', 'wall_seconds', 'cpu_seconds')}))
    print(f'{len(rows)} caches; {sum(r["cache_hash_matches"] for r in rows)} matching hashes')


if __name__ == '__main__':
    main()
