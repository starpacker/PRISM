"""Resume a read-only mdCATH metadata scan using source-identified records."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile
from multiprocessing import Pool

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prism.v2 import inventory  # noqa: E402

SHARD_DIR = ROOT / 'results/v2/p0/mdcath_shards'
CACHE = ROOT / 'results/v2/p0/inventory_cache.json'
SCHEMA = 1


def domain(path):
    return Path(path).stem.removeprefix('mdcath_dataset_')


def scan(path):
    return inventory.to_dict(inventory._h5_metadata(Path(path)))


def source(path):
    st = Path(path).stat()
    return dict(path=str(path), size=st.st_size, mtime_ns=st.st_mtime_ns)


def valid_row(row, path):
    if (row.get('dataset') != 'mdCATH' or row.get('system') != domain(path)
            or row.get('error') or not row.get('files')):
        return False
    prefix = f'{path}:{domain(path)}/'
    files = row['files']
    names = [r.get('path','') for r in files]
    return len(set(names)) == len(names) and all(
        name.startswith(prefix) and r.get('n_frames', 0) > 0 and not r.get('error')
        for name,r in zip(names,files,strict=True))


def migrate(row):
    result = dict(row, files=[dict(r,dt_ps=inventory.MDCATH_STRIDE_PS) for r in row['files']])
    if result['note'].startswith('~1 ns') or '1 ns sampling' not in result['note']:
        result['note'] = (f'1 ns sampling; {len(result["temperatures_k"])} temperatures; '
                          f'legacy metadata, natoms={result["n_atoms"]}')
    return result


def restore(cache, shard_dir, current, *, allow_legacy=False):
    completed = {}
    if allow_legacy:
        for row in cache.get('mdcath') or []:
            path = current.get(row['system'])
            if path and valid_row(row,path):
                completed[path] = migrate(row)
    # A content-keyed filename is not proof of identity by itself: verify each
    # row's recorded input, including root, byte size and modification time.
    for bundle in sorted(shard_dir.glob('inputs_*.json')):
        try:
            record = json.loads(bundle.read_bytes())
            if record['schema'] != SCHEMA or bundle.name != bundle_name(record['inputs']):
                continue
            entries = list(zip(record['inputs'],record['rows'],strict=True))
        except (OSError, ValueError, KeyError, TypeError):
            continue
        for fingerprint,row in entries:
            path = fingerprint['path']
            if current.get(domain(path)) == path and valid_row(row,path) and source(path) == fingerprint:
                completed[path] = migrate(row)
    return completed


def bundle_name(inputs):
    payload = json.dumps(inputs,sort_keys=True,separators=(',',':')).encode()
    return f'inputs_{sha256(payload).hexdigest()}.json'


def atomic_json(path, payload):
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,delete=False) as f:
        temp = Path(f.name)
        try:
            json.dump(payload,f,sort_keys=True)
            f.close()
            os.replace(temp,path)
        finally:
            temp.unlink(missing_ok=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--mdcath-root')
    ap.add_argument('--workers',type=int,default=32)
    ap.add_argument('--chunk',type=int,default=50)
    ap.add_argument('--dry-run',action='store_true',help='report reuse without writing or opening HDF5')
    ap.add_argument('--trust-legacy-cache',action='store_true',
                    help='reuse exact-path cache rows without historical size/mtime fingerprints')
    args = ap.parse_args(argv)
    if min(args.workers,args.chunk) < 1:
        ap.error('workers and chunk must be positive')
    if args.mdcath_root:
        root = Path(args.mdcath_root)
    else:
        import tomllib
        with (ROOT/'configs/local.toml').open('rb') as h:
            root = Path(tomllib.load(h)['paths']['mdcath'])
    files = [str(p) for p in sorted(root.resolve().glob('mdcath_dataset_*.h5'))]
    if not files:
        ap.error(f'no mdCATH files under {root}')
    current = {domain(f):f for f in files}
    cache = json.loads(CACHE.read_bytes()) if CACHE.exists() else {}
    done = restore(cache,SHARD_DIR,current,allow_legacy=args.trust_legacy_cache)
    todo = [p for p in files if p not in done]
    print(f'{len(files)} inputs; {len(done)} reusable; {len(todo)} pending',flush=True)
    if args.dry_run:
        return 0
    SHARD_DIR.mkdir(parents=True,exist_ok=True)
    if todo:
        with Pool(args.workers) as pool:
            for start in range(0,len(todo),args.chunk):
                chunk = todo[start:start+args.chunk]
                inputs = [source(p) for p in chunk]
                rows = pool.map(scan,chunk)
                if inputs != [source(p) for p in chunk]:
                    raise RuntimeError('inputs changed during metadata read')
                atomic_json(SHARD_DIR/bundle_name(inputs),dict(schema=SCHEMA,inputs=inputs,rows=rows))
                for path,row in zip(chunk,rows,strict=True):
                    if valid_row(row,path):
                        done[path] = row
                    else:
                        print(f'{path}: {row.get("error") or "invalid metadata"}',flush=True)
                print(f'{len(done)}/{len(files)} complete',flush=True)
    if set(done) != set(files):
        print('incomplete; cache not updated',flush=True)
        return 1
    cache['mdcath'] = [done[current[key]] for key in sorted(current)]
    atomic_json(CACHE,cache)
    print('cache updated',flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
