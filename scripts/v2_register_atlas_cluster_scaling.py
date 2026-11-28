"""Freeze nested training clusters and two one-step exposure schedules from static ATLAS metadata."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import tomllib

from Bio.SeqUtils import seq1
import mdtraj as md

from scripts import v2_benchmark_atlas_shared_kernel as kernel
from scripts import v2_benchmark_task_coverage as coverage

BASE = Path("results/benchmark")
CANONICAL = Path("data/splits/global_canonical.json")
EXTERNAL = BASE / "atlas_external_expansion_v1/config.json"
OUT = BASE / "atlas_cluster_scaling_v1"
SEED = 202611284
SIZES = (30, 60, 120)
GROUPS = ("phi", "psi", "distance", "gyration")


def budget(size, group, exposure):
    per_cluster = 64 if group in {"phi", "psi"} else 128
    if size not in SIZES or group not in GROUPS or exposure not in {"equal_total", "equal_cluster"}:
        raise ValueError("unregistered cluster count, physical group, or exposure")
    return per_cluster if exposure == "equal_cluster" else per_cluster * 30 // size


def rank(text):
    return sha256(f"{SEED}|{text}".encode()).hexdigest()


def length_bin(n):
    return (n - 60) // 30


def pdbid(system):
    return system[:4].lower()


def static_case(root, row):
    name = row["system"]
    pdb, xtc = Path(name)/f"{name}.pdb", Path(name)/f"{name}_prod_R1_fit.xtc"
    reference = md.load_pdb(str(root/pdb))
    seq = "".join(seq1(r.name) for r in reference.top.residues)
    if sha256(seq.encode()).hexdigest() != row["seq_hash"] or len(seq) != row["n_residues"]:
        raise ValueError("static PDB sequence/length does not match frozen canonical identity")
    queries = coverage.build_queries(reference)
    kinds = Counter(q["kind"] for q in queries)
    if min(kinds[g] for g in ("phi", "psi", "formation")) < 1 or kinds["formation"] != kinds["break"]:
        raise ValueError("static topology lacks a registered physical task")
    return dict(system=name, cluster=row["cluster"], track="train", replica=1, pdb=str(pdb), xtc=str(xtc),
                pdb_sha256=coverage._digest(root/pdb), seq_hash=row["seq_hash"], xtc_stat=coverage._tag(root/xtc),
                queries=queries)


def register(root):
    start = time.perf_counter()
    source = json.loads(CANONICAL.read_bytes())
    external = json.loads(EXTERNAL.read_bytes())["cases"]
    catalogue = source["systems"]
    atlas_by_id = {r["system"]: r for r in catalogue if r["dataset"] == "ATLAS"}
    cases, protocol, reference, parents = kernel.sources()
    old = [c for c, _ in cases if c["track"] == "train"]
    unseen = [c for c, _ in cases if c["track"] == "validation_protein"]
    held = [r for r in catalogue if r["split"] != "train"] + external
    held_pdb = {pdbid(r["system"]) for r in held}
    held_seq = {r["seq_hash"] for r in held}
    held_cluster = {r["cluster"] for r in held}
    group_sources, group_seqs = defaultdict(set), defaultdict(set)
    for r in catalogue:
        group_sources[r["cluster"]].add(pdbid(r["system"]))
        group_seqs[r["cluster"]].add(r["seq_hash"])
    reserved_pdb, used_clusters = set(held_pdb), set(held_cluster)
    reserved_seq = set(held_seq)
    admitted, failures = [], []
    exclusions = Counter()

    def register_one(row, original=None):
        cluster = row["cluster"]
        if (row["split"] != "train" or cluster in used_clusters or group_sources[cluster] & reserved_pdb
                or group_seqs[cluster] & reserved_seq):
            raise ValueError("source/sequence/cluster already assigned")
        case = static_case(root, row)
        if original is not None and case != original:
            raise ValueError("original native query or source differs from its frozen identity")
        reserved_pdb.update(group_sources[cluster])
        reserved_seq.update(group_seqs[cluster])
        used_clusters.add(cluster)
        admitted.append(dict(case, n_residues=row["n_residues"], cluster_pdb_sources=sorted(group_sources[cluster]),
                             cluster_seq_hashes=sorted(group_seqs[cluster]), index=len(admitted)))

    for case in old:
        register_one(atlas_by_id[case["system"]], case)
    if (len(admitted) != 30 or any(not 60 <= r["n_residues"] <= 149 for r in admitted)
            or {c["system"] for c in old} != {c["system"] for c,_ in cases if c["track"]=="validation_replica"}
            or {c["system"] for c in old} != {c["system"] for c,_ in cases if c["track"]=="validation_replica_3"}
            or any(c["cluster"] in used_clusters-held_cluster for c in unseen)):
        raise ValueError("unexpected canonical original or replica role")
    original_bins = Counter(length_bin(c["n_residues"]) for c in admitted)
    buckets = defaultdict(list)
    for row in sorted(atlas_by_id.values(), key=lambda r:(rank(r["system"]), r["system"])):
        if row["split"] != "train" or not 60 <= row["n_residues"] <= 149:
            continue
        buckets[length_bin(row["n_residues"])].append(row)
    for block in range(3):
        for bin_id in sorted(original_bins):
            got = 0
            while got < original_bins[bin_id]:
                row = buckets[bin_id].pop(0)
                group = row["cluster"]
                if group in used_clusters or group_sources[group] & reserved_pdb or group_seqs[group] & reserved_seq:
                    exclusions["cluster_source_or_sequence_already_reserved"] += 1
                    continue
                try:
                    register_one(row)
                except (ValueError, OSError) as exc:
                    failures.append(dict(system=row["system"], cluster=group, reason=str(exc)))
                    continue
                got += 1
    if len(admitted) != 120 or len({(c["xtc"], c["replica"]) for c in admitted}) != 120:
        raise ValueError("unverified nested denominator")
    role_counts = Counter(r["track"] for r in reference.values())
    if role_counts != {"validation_protein": 3*496, "validation_replica": 3*226, "validation_replica_3": 3*240}:
        raise ValueError("registered exact development denominator changed")
    for size in SIZES:
        if Counter(length_bin(c["n_residues"]) for c in admitted[:size]) != {
                bin_id: count*(size//30) for bin_id, count in original_bins.items()}:
            raise ValueError("length matching failed")
    parents.update({str(p):coverage._digest(p) for p in (CANONICAL, EXTERNAL)})
    return dict(schema="prism-atlas-nested-training-cluster-scaling-v1", parents=parents, seed=SEED,
        code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        source_sha256={str(p):coverage._digest(p) for p in (Path(__file__).relative_to(coverage.ROOT),
            Path("scripts/v2_benchmark_task_coverage.py"), Path("scripts/v2_benchmark_atlas_shared_kernel.py"))},
        cases=admitted, levels={str(n):[c["cluster"] for c in admitted[:n]] for n in SIZES},
        selection="original 30 frozen R1; three blocks match original counts in [60,89],[90,119],[120,149]; "
            "order within each bin by SHA256(seed|system); keep one R1 per unique canonical cluster; reject "
            "any depositor PDB or sequence shared by cluster members across admitted clusters or global validation/test",
        native_entries_in_all_training_clusters=len({r["cluster"] for r in atlas_by_id.values() if r["split"]=="train"}),
        held_pdb_ids=len(held_pdb), reserved_global_or_prospective_splits=["validation", "test"],
        locality="static PDB, sequence, R1 file stat only for new enrollments; no outcome-based replacement; "
                 "original 30 R1 share protein/PDB/sequence, never trajectory, with original R2 and R3",
        selection_skips=exclusions, static_failures=failures, original_length_bins=original_bins,
        families=kernel.FAMILIES, models=["var21","ema1ns"], exposure=["equal_total","equal_cluster"],
        per_cluster_windows={str(n):{ex:{g:budget(n,g,ex) for g in GROUPS} for ex in ("equal_total","equal_cluster")} for n in SIZES},
        schedule="one-step 21→1; hop 5; each group cycles its sorted physical queries across starts with a seeded offset; "
          "stable seeded permutation of starts per group per cluster, prefix of 128 or 64, then truncate by budget. "
          "T04 formation/break of the same residue pair contribute one training trace; only R1 scheduled exposure "
          "enters ridge, normalization and noise. Fixed ridge 1e-4; independent fits by phi, psi, distance, gyration.",
        inference="original 21 observations at 0.1 ns, 50 forward steps, common random numbers across all fits and original strong controls",
        metrics=dict(T02="circular energy",T04="event Brier",T11=protocol["metric"]),
        seeds={f:list(kernel.joint.seeds_and_blocks(f,protocol)[0]) for f in kernel.FAMILIES},
        paths_per_seed={f:kernel.trial.SAMPLES*kernel.joint.seeds_and_blocks(f,protocol)[1] for f in kernel.FAMILIES},
        development_rows_by_role=role_counts, contrasts="paired 5000-bootstrap equal canonical clusters, size120 vs30, 60 vs30, 120 vs60; "
            "within scale fixed total vs equal cluster; EMA vs VAR21 and both vs frozen strong same-window controls",
        bootstrap_seed=kernel.controls.BOOTSTRAP_SEED, elapsed_s=time.perf_counter()-start)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT/"config.json")
    args = parser.parse_args()
    root = Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
    config = register(root)
    coverage._write(args.out,config)
    print(args.out,coverage._digest(args.out),len(config["cases"]),flush=True)


if __name__ == "__main__":
    main()
