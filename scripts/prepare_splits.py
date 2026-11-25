"""Freeze dataset-wide MMseqs2 homology groups before pooled training."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import tomllib

from prism.splits import assign_splits
from Bio import SeqIO

from scripts.audit_data import dump, sequence, source_catalog


def cluster_hits(keys, pairs):
    parents = {key: key for key in keys}
    sources = {}

    def root(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    def union(a, b):
        a, b = sorted((root(a), root(b)))
        parents[b] = a

    for dataset, system in keys:
        pdb = system[:4].lower()
        k = dataset, system
        union(k, sources.setdefault(pdb, k))
    for a, b in pairs:
        union(a, b)
    return {key: ":".join(root(key)) for key in keys}


def read_cache(directory):
    metadata = json.loads((directory / "metadata.json").read_text())
    fasta = directory / "queries.fasta"
    digest = sha256(fasta.read_bytes()).hexdigest()
    if digest != metadata["query_fasta_sha256"]:
        raise ValueError("cached topology FASTA digest disagrees with its provenance record")
    ids = {record.id: str(record.seq) for record in SeqIO.parse(fasta, "fasta")}
    entries = {row["protein_id"]: row["sequence_sha256"] for row in metadata["proteins"]}
    if set(ids) != set(entries) or any(sha256(seq.encode()).hexdigest() != entries[k] for k, seq in ids.items()):
        raise ValueError("cached topology record ID or sequence checksum mismatch")
    return ids, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mdcath-index", type=Path, help="locally audited topology-only FASTA and metadata")
    parser.add_argument("--out", type=Path, default=Path("data/splits/global.json"))
    args = parser.parse_args()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    config = tomllib.loads(Path("configs/local.toml").read_text())
    catalog = source_catalog(config["paths"])
    keys = sorted((d, s) for d, systems in catalog.items() for s in systems)

    cached, cache_hash = read_cache(args.mdcath_index) if args.mdcath_index else ({}, None)
    print(f"catalogued {len(keys)} topology sources, with {len(cached)} verified cached sequences", flush=True)

    def load(key):
        d, s = key
        if d == "mdCATH" and s in cached:
            return cached[s], None
        try:
            return sequence(d, catalog[d][s]), None
        except (OSError, IndexError, ValueError, KeyError) as exc:
            return None, str(exc)

    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(load, keys))
    errors = [{"dataset": d, "system": s, "error": err}
              for (d, s), (_, err) in zip(keys, records, strict=True) if err]
    accepted = [(key, seq) for key, (seq, err) in zip(keys, records, strict=True) if not err]
    params = config["groups"]
    binary = params["mmseqs"]
    index = {f"seq{i}": key for i, (key, _) in enumerate(accepted)}
    fasta = "".join(f">seq{i}\n{seq}\n" for i, (_, seq) in enumerate(accepted))
    with TemporaryDirectory(prefix="prism-mmseqs-") as scratch:
        directory = Path(scratch)
        (directory / "all.fasta").write_text(fasta)
        options = ["--cov-mode", "0", "-c", str(params["coverage"]), "--min-seq-id", str(params["identity"]),
                   "--max-seqs", str(len(accepted)), "-s", "7.0", "--threads", "8",
                   "--format-output", "query,target,pident,qcov,tcov,evalue"]
        subprocess.run([binary, "easy-search", "all.fasta", "all.fasta", "hits.tsv", "tmp", *options],
                       check=True, cwd=directory)
        hits = (directory / "hits.tsv").read_text()

    pairs = []
    for line in hits.splitlines():
        a, b, identity, qcov, tcov, _ = line.split("\t")
        if (a != b and float(identity) >= 100 * params["identity"]
                and min(float(qcov), float(tcov)) >= params["coverage"]):
            pairs.append((index[a], index[b]))
    clusters = cluster_hits(list(index.values()), pairs)
    seed = config["smoke"]["seed"]
    assignments = assign_splits(clusters, seed)
    if any(assignments[a] != assignments[b] for a, b in pairs):
        raise RuntimeError("detected homologs crossed split")
    rows = [dict(dataset=d, system=s, n_residues=len(seq), seq_hash=sha256(seq.encode()).hexdigest(),
                 cluster=clusters[d, s], split=assignments[d, s]) for (d, s), seq in accepted]
    dump(args.out, {
        "git_commit": commit, "cached_mdcath_topology_fasta_sha256": cache_hash,
        "cached_mdcath_topology_count": len(cached),
        "mmseqs_version": subprocess.check_output([binary, "version"], text=True).strip(),
        "search_options": options, "seed": seed, "fasta_sha256": sha256(fasta.encode()).hexdigest(),
        "hit_sha256": sha256(hits.encode()).hexdigest(), "n_nonself_hits": len(pairs),
        "systems": rows, "excluded": errors,
    })
    print(f"{len(rows)} systems, {len(set(clusters.values()))} clusters, {len(pairs)} nonself hits, {len(errors)} exclusions")


if __name__ == "__main__":
    main()
