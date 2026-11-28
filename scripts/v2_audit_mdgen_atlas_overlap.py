"""Compare committed MDGen split metadata against the registered ATLAS task cohort."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess

from scripts import v2_benchmark_task_coverage as coverage


UPSTREAM = "81482a403b91c5a8437046da1d8d321ba97089cc"
CHECKPOINT = "bc90c66e7539f52c9d0514aeddd96c552061150a1eef3b10c120bc3aaff08015"
SPLIT_PATH = "data/splits/global_canonical.json"
SMOKE_PATH = "results/M0_mdgen.json"


def read_public_split(repo, name, canonical):
    path = f"splits/atlas_{name}.csv"
    payload = subprocess.check_output(["git", "-C", str(repo), "show", f"{UPSTREAM}:{path}"])
    records = list(csv.DictReader(io.StringIO(payload.decode())))
    names = {r["name"] for r in records}
    if len(names) != len(records) or not names <= canonical.keys():
        raise ValueError(f"published {name} sources must map one-to-one to the canonical registry")
    for row in records:
        if sha256(row["seqres"].encode()).hexdigest() != canonical[row["name"]]["seq_hash"]:
            raise ValueError(f"official sequence differs for {row['name']}")
    return names, path, sha256(payload).hexdigest()


def classify(system, cluster, by_split, groups):
    for split in ("train", "val"):
        if system in by_split[split]:
            return f"{split}_system"
        if cluster in groups[split]:
            return f"{split}_sequence_cluster"
    return "outside_published_train_val_clusters"


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--mdgen-repo", type=Path, default=Path("/liuyutian/Aevum/third_party/mdgen"))
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    cfg, archive = (args.protocol.with_suffix(f".{s}.json") for s in ("config", "coverage"))
    config, rows = (json.loads(f.read_bytes()) for f in (cfg, archive))
    if (config["schema"] != "prism-atlas-matched-task-protocol-v1" or rows["failures"]
            or rows["config_sha256"] != coverage._digest(cfg)):
        raise ValueError("overlap audit requires the verified frozen ATLAS task cohort")
    split_path = coverage.ROOT / SPLIT_PATH
    split_sha = coverage._digest(split_path)
    if config["parents"][SPLIT_PATH] != split_sha:
        raise ValueError("the original sequence-group split changed")
    source = json.loads(split_path.read_bytes())
    canonical = {r["system"]: r for r in source["systems"] if r["dataset"] == "ATLAS"}
    by_split, hashes = {}, {}
    for name in ("train", "val", "test"):
        by_split[name], path, hashes_entry = read_public_split(args.mdgen_repo, name, canonical)
        hashes[path] = hashes_entry
    if sum(map(len, by_split.values())) != len(set.union(*by_split.values())):
        raise ValueError("published MDGen split lists overlap by system")
    groups = {name: {canonical[system]["cluster"] for system in systems} for name, systems in by_split.items()}
    smoke_path = coverage.ROOT / SMOKE_PATH
    smoke = json.loads(smoke_path.read_bytes())
    if (smoke["upstream_commit"] != UPSTREAM or smoke["checkpoint_sha256"] != CHECKPOINT
            or smoke["status"] != "generated"):
        raise ValueError("the overlap audit does not refer to the executed native checkpoint")
    trajectories, origins, records = defaultdict(Counter), defaultdict(Counter), []
    for row, registered in zip(rows["rows"], config["cases"], strict=True):
        rec = row["record"]
        if any(registered[k] != val for k, val in rec.items()) or canonical[rec["system"]]["cluster"] != rec["cluster"]:
            raise ValueError("canonical membership changed for a frozen task trajectory")
        system, cluster, track = (rec[k] for k in ("system", "cluster", "track"))
        status = classify(system, cluster, by_split, groups)
        aligned = sum(w["tasks"] is not None for w in row["risk"])
        trajectories[track][status] += 1
        origins[track][status] += aligned
        memberships = [name for name, systems in by_split.items() if system in systems]
        records.append(dict(rec, published_system_memberships=memberships, overlap=status, common_origins=aligned))
    code = Path(__file__).resolve()
    coverage._write(args.out, dict(schema="prism-mdgen-atlas-cohort-overlap-v1", upstream_commit=UPSTREAM,
        checkpoint_sha256=CHECKPOINT, native_stride_ns=smoke["native_dt_ns"], native_history_frames=1,
        scope="published train/validation assignments and the canonical sequence groups for this task registry",
        interpretation="outside published clusters is an overlap screen; the original checkpoint training log is unavailable",
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(), code_sha256=coverage._digest(code),
        published_split_sha256=hashes, published_split_counts={name: len(systems) for name, systems in by_split.items()},
        canonical_sequence_search=source["search_options"], parents={str(cfg): coverage._digest(cfg), str(archive): coverage._digest(archive),
            SPLIT_PATH: split_sha, SMOKE_PATH: coverage._digest(smoke_path)}, trajectories=dict(trajectories),
        common_origins=dict(origins), rows=records))
    print(args.out, coverage._digest(args.out), dict(origins), flush=True)


if __name__ == "__main__":
    main()
