"""P0 data & task audit (design v2.0 §6, §10).

Produces, under ``results/v2/p0``:

* ``dataset_inventory.json``  measured per-system metadata (ATLAS, mdCATH)
* ``task_registry.yaml``      the 18 declared tasks and their requirements
* ``task_coverage.csv``       measured support per task (ready/partial/blocked)
* ``splits.json``             frozen split summary + hash of the canonical file

Only local files are read.  Raw trajectories are opened read-only and never
copied.  Long scans are cached in ``inventory_cache.json`` so an interrupted
run resumes instead of restarting.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prism.v2 import coverage, inventory, registry  # noqa: E402
from prism.v2.version import code_version  # noqa: E402

OUT = ROOT / "results" / "v2" / "p0"
CACHE = OUT / "inventory_cache.json"


def code_commit():
    return code_version()["commit"]


def local_paths():
    with (ROOT / "configs" / "local.toml").open("rb") as handle:
        cfg = tomllib.load(handle)
    return Path(cfg["paths"]["atlas"]), Path(cfg["paths"]["mdcath"])


def _load_cache() -> dict:
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    return {"atlas": None, "mdcath": None}


def _save_cache(cache: dict) -> None:
    CACHE.write_text(json.dumps(cache, indent=1, sort_keys=True))


def _cached(cache: dict, key: str) -> list | None:
    return None if cache.get(key) is None else list(cache[key])


def _scan(root: Path, cache: dict, key: str, sample: int | None,
          scan_fn, chunk: int, total: int | None) -> list:
    """Scan in chunks, persisting after each one so a kill loses at most one.

    ``sample`` is a smoke-test path only; it never populates the cache, so a
    short run cannot masquerade as the full inventory.
    """
    if sample is not None:
        return scan_fn(root, limit=sample)
    stored = _cached(cache, key)
    if stored is not None and total is not None and len(stored) >= total:
        return [inventory.from_dict(d) for d in stored[:total]]
    cache[key] = stored or []
    start = len(cache[key])
    while total is None or start < total:
        n = chunk if total is None else min(chunk, total - start)
        batch = scan_fn(root, limit=n, offset=start)
        if not batch:
            break
        cache[key].extend(inventory.to_dict(s) for s in batch)
        _save_cache(cache)
        start += len(batch)
        print(f"  {key}: {start}" + (f"/{total}" if total else ""), flush=True)
        if len(batch) < n:
            break
    return [inventory.from_dict(d) for d in cache[key]]


def scan_atlas(root: Path, cache: dict, sample: int | None):
    total = sum(1 for p in root.iterdir() if p.is_dir())
    return _scan(root, cache, "atlas", sample,
                 inventory.atlas_systems, 200, total)


def scan_mdcath(root: Path, cache: dict, sample: int | None):
    total = len(list(root.glob("mdcath_dataset_*.h5")))
    rows = _scan(root, cache, "mdcath", sample, inventory.mdcath_systems, 200, total)
    # Legacy caches contain valid frame counts with an incorrect inferred stride.
    return [replace(row, files=tuple(replace(rep, dt_ps=inventory.MDCATH_STRIDE_PS)
                                     for rep in row.files),
                    note=row.note.replace("1 ns per replica", "1 ns sampling"))
            for row in rows]


def _fact_block(systems, root):
    return {**inventory.summarise(systems, root),
            **inventory.dataset_facts(systems),
            "listing_hash": inventory.file_listing_hash(systems)}


def splits_block():
    path = ROOT / "data" / "splits" / "global_canonical.json"
    digest = sha256(path.read_bytes()).hexdigest()
    raw = json.loads(path.read_text())
    counts: dict[str, dict[str, int]] = {}
    for entry in raw["systems"]:
        d = counts.setdefault(entry["dataset"], {})
        d[entry["split"]] = d.get(entry["split"], 0) + 1
    return {
        "source": str(path.relative_to(ROOT)),
        "sha256": digest,
        "git_commit": raw.get("git_commit"),
        "read_with_code": code_version(),
        "seed": raw.get("seed"),
        "n_systems": len(raw["systems"]),
        "counts": counts,
        "protocol": "grouped by sequence-similarity cluster and dataset; "
                    "frozen before any trajectory fitting",
        "declaration": "test folds are excluded from model selection, thresholds, "
                       "normalisation and statistical-rule fitting for every stage",
    }


def evaluate(facts, systems_by_dataset):
    return coverage.table(facts)


def write_csv(rows, path: Path):
    fields = ["task", "name", "declared_status", "coverage_status", "datasets",
              "missing_datasets", "horizon_ns", "data_support", "missing_features",
              "evaluator", "notes"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_yaml(rows, path: Path):
    """Minimal YAML emitter — avoids a PyYAML dependency for a flat table."""
    lines = ["# PRISM v2 task registry (design v2.0 §6)", f"# code_commit: {code_commit()}", "tasks:"]
    for r in rows:
        lines.append(f"  - id: {r['task']}")
        lines.append(f"    name: {_y(r['name'])}")
        lines.append(f"    declared_status: {r['declared_status']}")
        lines.append(f"    coverage_status: {r['coverage_status']}")
        lines.append(f"    datasets: [{', '.join(r['datasets'].split(','))}]")
        lines.append(f"    horizon_ns: \"{r['horizon_ns']}\"")
        lines.append(f"    evaluator: {r['evaluator'] or 'none'}")
        lines.append(f"    data_support: {_y(r['data_support'])}")
        lines.append(f"    missing_features: {_y(r['missing_features'])}")
        lines.append(f"    notes: {_y(r['notes'])}")
    path.write_text("\n".join(lines) + "\n")


def _y(text: str) -> str:
    return '"' + str(text).replace('\\', '\\\\').replace('"', '\\"') + '"'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas-sample", type=int, default=None)
    ap.add_argument("--mdcath-sample", type=int, default=None)
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    cache = _load_cache()
    atlas_root, mdcath_root = local_paths()

    print(f"scanning ATLAS  {atlas_root}")
    atlas = scan_atlas(atlas_root, cache, args.atlas_sample)
    print(f"  {len(atlas)} systems")
    print(f"scanning mdCATH {mdcath_root}")
    mdcath = scan_mdcath(mdcath_root, cache, args.mdcath_sample)
    print(f"  {len(mdcath)} systems")

    version = code_version()
    inventory_doc = {
        "schema": "prism-v2-p0-inventory",
        "code_commit": version["commit"],
        "code_version": version,
        "datasets": {
            "ATLAS": _fact_block(atlas, atlas_root),
            "mdCATH": _fact_block(mdcath, mdcath_root),
            "FastFolding": {"present": False,
                            "note": inventory.DECLARED_DATASETS["FastFolding"]},
        },
        "systems": {"ATLAS": [inventory.to_dict(s) for s in atlas],
                    "mdCATH": [inventory.to_dict(s) for s in mdcath]},
    }
    digest = sha256(json.dumps(inventory_doc, sort_keys=True).encode()).hexdigest()
    inventory_doc["content_hash"] = digest
    (OUT / "dataset_inventory.json").write_text(
        json.dumps(inventory_doc, indent=1, sort_keys=True))

    facts = coverage.facts_from_inventory(inventory_doc["datasets"]["ATLAS"],
                                          inventory_doc["datasets"]["mdCATH"])
    rows = evaluate(facts, {"ATLAS": atlas, "mdCATH": mdcath})
    write_csv(rows, OUT / "task_coverage.csv")
    write_yaml(rows, OUT / "task_registry.yaml")
    (OUT / "splits.json").write_text(json.dumps(splits_block(), indent=2))

    summary = {}
    for r in rows:
        summary[r["coverage_status"]] = summary.get(r["coverage_status"], 0) + 1
    print("\ncoverage status:", summary)
    print(f"inventory content_hash={digest}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())