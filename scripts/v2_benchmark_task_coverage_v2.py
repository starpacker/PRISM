"""Extend the frozen ATLAS T02/T04 development coverage to more training clusters."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib

from Bio.SeqUtils import seq1
import mdtraj as md

from scripts import v2_benchmark_task_coverage as base


ARCHIVE_CONFIG = base.DEST / "task_coverage_atlas_t02_t04_config.json"
ARCHIVE_RESULT = base.DEST / "task_coverage_atlas_t02_t04_raw.json"
ARCHIVE_CONFIG_HASH = "8f5b298d797dbafbcf0c685e5b8f53f8bba17698782a878de3571a6ee3861206"
ARCHIVE_RESULT_HASH = "e59b72c6fdacd8d7a89fb7616ada0c5ad21af803e7bce8019f2966aab52362ff"
SEED = 20261128
ADDED_TRAIN_CLUSTERS = 24
SCHEMA = "prism-benchmark-task-coverage-v2"
KEY_FIELDS = ("system", "cluster", "replica", "track")
HISTORICAL_SPLITS = (
    "data/splits/smoke.json",
    "data/splits/atlas_phase2_cohort.json",
    "data/splits/atlas_phase4_registry.json",
    "data/splits/atlas_phase5_pool.json",
    "results/v2/p2/atlas_t01_pilot_config.json",
)


def ranked_train_clusters(rows, excluded, seed):
    groups = defaultdict(list)
    for row in rows:
        if (row["dataset"] == "ATLAS" and row["split"] == "train"
                and 60 <= row["n_residues"] <= 150 and row["cluster"] not in excluded):
            groups[row["cluster"]].append(row)
    clusters = sorted(groups, key=lambda cluster: (sha256(f"{seed}:{cluster}".encode()).hexdigest(), cluster))
    return [(cluster, sorted(groups[cluster], key=lambda row: row["system"])) for cluster in clusters]


def _historical_tests():
    smoke, phase2, phase4, phase5, t01 = (
        json.loads((base.ROOT / file).read_bytes()) for file in HISTORICAL_SPLITS
    )
    rows = [*smoke, *phase2["cohort"], *phase4["cohort"]["test"],
            *phase5["cohort"]["test"], *t01["systems"]["test"]]
    return {row["cluster"] for row in rows if row.get("split", "test") == "test"}


def _load_archive():
    if base._digest(ARCHIVE_CONFIG) != ARCHIVE_CONFIG_HASH or base._digest(ARCHIVE_RESULT) != ARCHIVE_RESULT_HASH:
        raise ValueError("archived coverage files changed")
    config = json.loads(ARCHIVE_CONFIG.read_bytes())
    result = json.loads(ARCHIVE_RESULT.read_bytes())
    if (result["protocol_sha256"] != ARCHIVE_CONFIG_HASH or result["failures"] or result["freeze_failures"]
            or len(result["rows"]) != len(config["cases"])):
        raise ValueError("archived coverage was not complete under its registered protocol")
    if any(base._digest(base.ROOT / file) != value for file, value in result["source_sha256"].items()):
        raise ValueError("archived observation or label implementation changed")
    return config, result


def static_cases(atlas_root, row):
    """Read one PDB and stat, but do not open, the two replica files."""
    system = row["system"]
    pdb = atlas_root / system / f"{system}.pdb"
    paths = {replica: pdb.with_name(f"{system}_prod_R{replica}_fit.xtc") for replica in (1, 2)}
    if not all(path.is_file() and path.stat().st_size > 0 for path in paths.values()):
        raise ValueError("missing or empty R1/R2 trajectory")
    if paths[1].samefile(paths[2]):
        raise ValueError("R1 and R2 point to the same file")
    reference = md.load_pdb(str(pdb))
    sequence = "".join(seq1(residue.name) for residue in reference.topology.residues)
    if reference.n_frames != 1 or sha256(sequence.encode()).hexdigest() != row["seq_hash"]:
        raise ValueError("static reference does not match the canonical sequence")
    queries = base.build_queries(reference)
    if {query["family"] for query in queries} != {"T02", "T04"}:
        raise ValueError("static topology lacks T02 or T04 support")
    common = dict(system=system, cluster=row["cluster"], seq_hash=row["seq_hash"],
                  pdb=str(pdb.relative_to(atlas_root)), pdb_sha256=base._digest(pdb), queries=queries)
    return [
        dict(common, track=track, replica=replica, xtc=str(paths[replica].relative_to(atlas_root)),
             xtc_stat=base._tag(paths[replica]))
        for replica, track in ((1, "train"), (2, "validation_replica"))
    ]


def freeze_extension(atlas_root):
    predecessor, _ = _load_archive()
    seen = {case["cluster"] for case in predecessor["cases"]}
    historical_tests = _historical_tests()
    canonical = json.loads(base.INPUTS[0].read_bytes())["systems"]
    candidates = ranked_train_clusters(canonical, seen | historical_tests, SEED)
    added, rejected = [], []
    for cluster, rows in candidates:
        for row in rows:
            try:
                added.extend(static_cases(atlas_root, row))
            except (OSError, ValueError, RuntimeError) as exc:
                rejected.append(dict(cluster=cluster, system=row["system"], reason=str(exc)))
                continue
            break
        if len(added) == ADDED_TRAIN_CLUSTERS * 2:
            break
    if len(added) != ADDED_TRAIN_CLUSTERS * 2:
        raise ValueError(f"only {len(added) // 2} static-eligible training clusters")
    parent_hashes = dict(predecessor["parent_hashes"])
    for path in (ARCHIVE_CONFIG, ARCHIVE_RESULT, *(base.ROOT / file for file in HISTORICAL_SPLITS)):
        parent_hashes[str(path.relative_to(base.ROOT))] = base._digest(path)
    return dict(
        predecessor, schema=SCHEMA, seed=SEED, parent_hashes=parent_hashes,
        cases=[*predecessor["cases"], *added],
        extension=dict(
            added_train_clusters=ADDED_TRAIN_CLUSTERS, archived_cases=len(predecessor["cases"]),
            candidates=len(candidates), static_eligibility_rejections=rejected,
            historical_test_clusters_excluded=len(historical_tests),
            rule="canonical train ATLAS clusters and 60–150 residues, excluding archived and historical test "
                 "clusters; seed hash ranks clusters, name ranks representatives; both replica files plus static PDB"
        ),
    )


def _key(row):
    return tuple(row[field] for field in KEY_FIELDS)


def validate_reused_row(case, row):
    """Check the archived label grid, task identities and case source before reuse."""
    if _key(case) != _key(row) or case["xtc"] != row["source_file"]:
        raise ValueError("archived row source disagrees with the frozen case")
    history = round(base.HISTORY_NS / base.STRIDE_NS) + 1
    horizon = round(base.HORIZON_NS / base.STRIDE_NS)
    last_onset = horizon - round(base.DWELL_NS / base.STRIDE_NS) + 1
    starts = list(base.window_origins(row["sampled_frames"], history, horizon))
    groups = (("family", "family"), ("kind", "kind"), ("metric", "metric"))
    for task, score in zip(case["queries"], row["queries"], strict=True):
        if (task["task"]["id"] != score["task_id"] or score["candidate_windows"] != len(starts)
                or any(task[left] != score[right] for left, right in groups)):
            raise ValueError("archived query or window definition disagrees with the frozen task")
        if task["family"] == "T02":
            metric = score["persistence_circular_energy"]
            if score["eligible_starts"] != starts or len(metric) != len(starts) or not all(map(isfinite, metric)):
                raise ValueError("archived torsion labels do not match the frozen window grid")
        else:
            windows = score["risk_windows"]
            origins = [window["start"] for window in windows]
            if origins != sorted(set(origins)) or not set(origins).issubset(starts):
                raise ValueError("archived event windows do not match the frozen grid")
            if any(w["event_lead"] is not None and not 1 <= w["event_lead"] <= last_onset for w in windows):
                raise ValueError("archived event onset cannot complete its frozen dwell")


def measure_extension(atlas_root, config_path, workers):
    start = perf_counter()
    config = json.loads(config_path.read_bytes())
    if config["schema"] != SCHEMA:
        raise ValueError("unknown coverage extension schema")
    if any(base._digest(base.ROOT / file) != value for file, value in config["parent_hashes"].items()):
        raise ValueError("frozen coverage extension inputs changed")
    earlier, earlier_result = _load_archive()
    count = config["extension"]["archived_cases"]
    if config["cases"][:count] != earlier["cases"]:
        raise ValueError("frozen extension changed archived case definitions")
    cached = {_key(row): row for row in earlier_result["rows"]}
    output = []
    for case in config["cases"][:count]:
        if (base._digest(atlas_root / case["pdb"]) != case["pdb_sha256"]
                or base._tag(atlas_root / case["xtc"]) != case["xtc_stat"]):
            raise ValueError(f"archived source metadata changed: {case['system']}")
        row = cached[_key(case)]
        validate_reused_row(case, row)
        output.append(row)

    def measure_case(case):
        tick = perf_counter()
        try:
            row = base._case_coverage(atlas_root, case, config)
            return dict(row, seconds=perf_counter() - tick), None
        except (OSError, ValueError, RuntimeError) as exc:
            return None, dict(system=case["system"], track=case["track"], detail=str(exc))

    failures = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for row, failure in executor.map(measure_case, config["cases"][count:]):
            if failure is None:
                output.append(row)
            else:
                failures.append(failure)
    source = Path(__file__).resolve()
    return dict(
        schema=SCHEMA, protocol_sha256=base._digest(config_path),
        code_commit=subprocess.check_output(["git", "-C", str(base.ROOT), "rev-parse", "HEAD"], text=True).strip(),
        source_sha256={**earlier_result["source_sha256"], str(source.relative_to(base.ROOT)): base._digest(source)},
        archived_cases_reused=count, new_cases_measured=len(output) - count,
        rows=output, failures=failures, summary=base.summarize(output, config["coverage_gate"]),
        workers=workers, elapsed_s=perf_counter() - start,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "measure"))
    parser.add_argument("--output", type=Path, default=base.DEST)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    options = parser.parse_args()
    dataset = Path(tomllib.loads((base.ROOT / "configs/local.toml").read_text())["paths"]["atlas"])
    config = options.output / "task_coverage_atlas_t02_t04_v2_config.json"
    if options.action == "freeze":
        base._write(config, freeze_extension(dataset))
        print(config, base._digest(config), flush=True)
        return
    result_path = options.output / "task_coverage_atlas_t02_t04_v2_raw.json"
    result = measure_extension(dataset, config, options.workers)
    base._write(result_path, result)
    print(result_path, base._digest(result_path), flush=True)
    print(json.dumps(result["summary"], sort_keys=True))
    if result["failures"]:
        raise SystemExit("coverage contains recorded failures")


if __name__ == "__main__":
    main()
