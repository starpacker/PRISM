"""Measure registered MDCATH-E2 regional DSSP event coverage on development data."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib

import h5py
import mdtraj as md
import numpy as np

from prism.data import md_group, md_residue_keys, md_sequence, mdcath_pdb_records
from prism.instability_data import event_outcome
from scripts.v2_benchmark_task_coverage import DEST, ROOT, _digest, _tag, _write


REFERENCE_COMMIT = "98629f0b0cbcfc091b55a94e60ff0479b8df16dd"
FOLD_MANIFEST = "data/splits/atom_alignment.json"
PROTOCOL_PATH = "configs/atom_alignment.toml"
LABEL_SOURCE = "prism/atom_data.py"
CANONICAL = ROOT / "data/splits/global_canonical.json"
SCHEMA = "prism-benchmark-mdcath-t07-coverage-v1"
THRESHOLD = 0.25
DWELL = 3
STRIDE_NS = 1.0
DSSP_SYMBOLS = (b" ", b"C", b"H", b"G", b"I", b"E", b"B", b"S", b"T", b"P")


def select_regions(codes, chains):
    """The longest static helix/strand runs from the registered E2 builder."""
    if len(codes) != len(chains):
        raise ValueError("DSSP and chain dimensions disagree")
    boundaries = np.flatnonzero((codes[1:] != codes[:-1]) | (chains[1:] != chains[:-1])) + 1
    segments = [(str(codes[indices[0]]), indices) for indices in np.split(np.arange(len(codes)), boundaries)
                if len(indices) >= 3 and codes[indices[0]] in ("H", "E")]
    helix, strand = (
        sorted([segment for segment in segments if segment[0] == code],
               key=lambda segment: (-len(segment[1]), segment[1][0]))
        for code in ("H", "E")
    )
    picked = [group[index] for index in range(max(len(helix), len(strand)))
              for group in (helix, strand) if index < len(group)][:4]
    return [
        dict(code=code, residues=residues.tolist(), query=f"regional_instability/{code}{residues[0]}-{residues[-1]}",
             heldout_query=index == len(picked) - 1)
        for index, (code, residues) in enumerate(picked)
    ]


def _reference_regions(domain):
    """Rebuild the registered static reference backbone from its embedded PDB."""
    records = mdcath_pdb_records(domain)
    keys = md_residue_keys(records)
    residue = np.r_[0, np.cumsum([a != b for a, b in zip(keys[1:], keys[:-1], strict=True)])]
    names = [line[12:16].strip() for line in records]
    xyz = np.asarray([[line[p:p + 8] for p in (30, 38, 46)] for line in records], np.float32) * 0.1
    ca = np.flatnonzero(np.array(names) == "CA")
    if len(ca) != domain.attrs["numResidues"] or not np.array_equal(residue[ca], np.arange(residue[-1] + 1)):
        raise ValueError("static C-alpha residue inventory disagrees with the source")
    topology = md.Topology()
    chain_ids, coordinates = [], []
    for i, name in enumerate(names):
        if i == 0 or residue[i] != residue[i - 1]:
            if (i == 0 or keys[i][:2] != keys[i - 1][:2]
                    or np.linalg.norm(xyz[ca[residue[i]]] - xyz[ca[residue[i] - 1]]) > 0.55):
                chain = topology.add_chain()
            res = topology.add_residue(records[i][17:20].strip(), chain)
            chain_ids.append(chain.index)
        if name in ("N", "CA", "C", "O", "OT1", "O1"):
            normal = "O" if name in ("OT1", "O1") else name
            topology.add_atom(normal, md.element.get_by_symbol(normal[0]), res)
            coordinates.append(xyz[i])
    reference = md.Trajectory(np.asarray(coordinates)[None], topology)
    codes = md.compute_dssp(reference, simplified=True)[0]
    regions = select_regions(codes, np.asarray(chain_ids))
    for region in regions:
        region["pdb_residue_keys"] = [list(keys[ca[index]]) for index in region["residues"]]
    return regions


def regional_loss(dssp, region):
    """Fraction of residues whose DSSP class differs from the static region."""
    codes = {"H": (b"H", b"G", b"I"), "E": (b"E", b"B")}
    code = region["code"]
    residues = region["residues"]
    if dssp.ndim != 2 or not residues or min(residues) < 0 or max(residues) >= dssp.shape[1]:
        raise ValueError("invalid residue indexing for local DSSP")
    same = np.isin(dssp[:, residues], codes[code])
    return (1 - same.mean(axis=1)).astype(np.float32)


def read_native_dssp(dataset, max_frames):
    """Read ASCII class bytes from fixed-width or variable-length HDF5 strings."""
    if h5py.check_string_dtype(dataset.dtype) is None:
        raise ValueError("expected native DSSP string records")
    values = dataset[:max_frames]
    valid = np.isin(values, DSSP_SYMBOLS)
    if not valid.all():
        raise ValueError(f"unknown or non-single-character DSSP class: {values[~valid][0]!r}")
    return values.astype("S1", copy=False)


def event_labels(values, starts, horizon):
    eligible_origins, positive_onset_frames = [], []
    initial_event_state = incomplete_future = 0
    for origin in starts:
        window = values[origin:origin + horizon + 1]
        if len(window) != horizon + 1 or not np.isfinite(window).all():
            incomplete_future += 1
            continue
        eligible, event = event_outcome(values, origin, horizon, THRESHOLD, DWELL)
        if not eligible:
            initial_event_state += 1
            continue
        eligible_origins.append(origin)
        if event:
            inside = window[1:] >= THRESHOLD
            onsets = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(inside, DWELL).all(axis=1))
            positive_onset_frames.append([origin, origin + 1 + int(onsets[0])])
    return dict(eligible_origins=eligible_origins, positive_onset_frames=positive_onset_frames,
                initial_event_state=initial_event_state, incomplete_future=incomplete_future)


def _reference_file(path):
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{REFERENCE_COMMIT}:{path}"])


def _load_parent():
    documents = {name: _reference_file(name) for name in (FOLD_MANIFEST, PROTOCOL_PATH, LABEL_SOURCE)}
    hashes = {name: sha256(value).hexdigest() for name, value in documents.items()}
    manifest = json.loads(documents[FOLD_MANIFEST])
    protocol = tomllib.loads(documents[PROTOCOL_PATH].decode())
    if (manifest["config_sha"] != hashes[PROTOCOL_PATH]
            or manifest["inputs"]["global_canonical"] != _digest(CANONICAL)):
        raise ValueError("registered atom-branch protocol or canonical sequence grouping changed")
    return manifest, protocol, hashes


def freeze(mdcath_root):
    """Register exact region queries and existing TRAIN/DEV roles before DSSP reads."""
    manifest, registered, hashes = _load_parent()
    canonical = {(row["dataset"], row["system"]): row for row in json.loads(CANONICAL.read_bytes())["systems"]}
    tracks = (
        ("train", "train", registered["train_replicas"]),
        ("validation_protein", "validation", [registered["validation_replica"]]),
    )
    domains, failures = [], []
    cluster_sets = {}
    for track, fold, replicas in tracks:
        cluster_sets[track] = set()
        for source in manifest["folds"][fold]:
            system = source["system"]
            row = canonical["mdCATH", system]
            if row["split"] != fold or any(row[key] != source[key] for key in ("cluster", "seq_hash", "n_residues")):
                raise ValueError(f"canonical group changed for {system}")
            if row["cluster"] in cluster_sets[track]:
                raise ValueError(f"duplicate canonical group in {track}")
            cluster_sets[track].add(row["cluster"])
            path = mdcath_root / source["file"]
            try:
                identity = _tag(path)
                with h5py.File(path, "r") as file:
                    domain = md_group(file)
                    if domain.name.split("/")[-1] != system or sha256(md_sequence(domain).encode()).hexdigest() != row["seq_hash"]:
                        raise ValueError("embedded reference does not match canonical sequence or system")
                    reference_digest = sha256(domain["pdbProteinAtoms"][()]).hexdigest()
                    regions = _reference_regions(domain)
                    domains.append(dict(source, track=track, replicas=replicas, file_stat=identity,
                                        reference_pdb_sha256=reference_digest, queries=regions))
            except (OSError, ValueError, RuntimeError) as exc:
                failures.append(dict(system=system, track=track, detail=str(exc)))
    if cluster_sets["train"] & cluster_sets["validation_protein"]:
        raise ValueError("training and development share sequence clusters")
    return dict(
        schema=SCHEMA, family="T07", task="MDCATH-E2", metric="window Brier",
        purpose="coverage only, registered seen regional instability queries on TRAIN/DEV tracks",
        parent=dict(commit=REFERENCE_COMMIT, source_sha256=hashes, canonical_sha256=_digest(CANONICAL)),
        seed=registered["split_seed"], temperatures=registered["temperatures"], max_frames=registered["frames"],
        history_ns=registered["history_ns"], stride_ns=STRIDE_NS, horizon_ns=registered["horizon_ns"],
        training_stride_frames=registered["train_stride"], validation_origins=registered["eval_starts"],
        status="development_only",
        label=dict(
            reference="static embedded PDB and frozen same-chain helical/strand runs, length >= 3",
            query="longest runs interleaved helix and strand; last region held out, as registered",
            loss="fraction of residues no longer in their static DSSP regular class (H/G/I versus E/B)",
            origin="complete, finite past boundary and future; loss strictly below 0.25 at origin",
            event="loss >= 0.25 for three consecutive future samples",
            threshold=THRESHOLD, dwell_frames=DWELL,
        ),
        groups={name: sorted(values) for name, values in cluster_sets.items()},
        domains=domains, freeze_failures=failures,
        coverage_gate=dict(min_positive_clusters=10, min_distinct_region_episodes=50),
    )


def native_series(root, case, config):
    """Read the registered native DSSP series without loading coordinates."""
    path = root / case["file"]
    if _tag(path) != case["file_stat"]:
        raise ValueError("source fingerprint changed after freeze")
    with h5py.File(path, "r") as file:
        domain = md_group(file)
        if sha256(domain["pdbProteinAtoms"][()]).hexdigest() != case["reference_pdb_sha256"]:
            raise ValueError("embedded static PDB changed after freeze")
        for temperature in config["temperatures"]:
            for replica in case["replicas"]:
                trace = domain[str(temperature)][str(replica)]
                coordinates = trace["coords"]
                dssp_dataset = trace["dssp"]
                if (coordinates.attrs.get("unit") != "Angstrom" or coordinates.shape[0] != trace.attrs["numFrames"]
                        or dssp_dataset.shape != (coordinates.shape[0], case["n_residues"])):
                    raise ValueError(f"invalid trajectory/label metadata for {trace.name}")
                dssp = read_native_dssp(dssp_dataset, config["max_frames"])
                yield dict(system=case["system"], cluster=case["cluster"], track=case["track"],
                           temperature_k=temperature, replica=replica, frames_read=len(dssp),
                           dssp_bytes=dssp.nbytes), dssp
    if _tag(path) != case["file_stat"]:
        raise ValueError("source fingerprint changed during DSSP measurement")


def window_grid(config):
    horizon = round(config["horizon_ns"] / config["stride_ns"])
    width = 1 + round(config["history_ns"] / config["stride_ns"])
    return width, horizon


def origin_grid(config, track, frames):
    if track == "train":
        width, horizon = window_grid(config)
        return list(range(width - 1, frames - horizon, config["training_stride_frames"]))
    return config["validation_origins"]


def _domain_rows(root, case, config):
    rows = []
    _, horizon = window_grid(config)
    for row, dssp in native_series(root, case, config):
        starts = origin_grid(config, case["track"], len(dssp))
        queries = []
        for region in case["queries"]:
            if region["heldout_query"]:
                continue
            values = regional_loss(dssp, region)
            labels = event_labels(values, starts, horizon)
            queries.append(dict(query=region["query"], code=region["code"], candidate_origins=len(starts), **labels))
        rows.append(dict(row, queries=queries))
    return rows


def summarize(rows):
    groups = defaultdict(lambda: dict(clusters=set(), series=set(), positive_clusters=set(), positive_replicas=set(),
                                     positive_origins=set(), distinct_region_episodes=set(), registered_queries=set(),
                                     candidate_query_windows=0, eligible_query_windows=0, positive_query_windows=0,
                                     initial_event_state=0, incomplete_future=0))
    for row in rows:
        series = (row["system"], row["temperature_k"], row["replica"])
        prefix = f'{row["track"]}:{row["temperature_k"]}'
        groups[prefix + ":all"]["clusters"].add(row["cluster"])
        groups[prefix + ":all"]["series"].add(series)
        for query in row["queries"]:
            for suffix in ("all", query["code"]):
                group = groups[f"{prefix}:{suffix}"]
                group["clusters"].add(row["cluster"])
                group["series"].add(series)
                group["registered_queries"].add((row["system"], query["query"]))
                group["candidate_query_windows"] += query["candidate_origins"]
                group["eligible_query_windows"] += len(query["eligible_origins"])
                group["initial_event_state"] += query["initial_event_state"]
                group["incomplete_future"] += query["incomplete_future"]
                positives = query["positive_onset_frames"]
                group["positive_query_windows"] += len(positives)
                if positives:
                    group["positive_clusters"].add(row["cluster"])
                    group["positive_replicas"].add(series)
                    group["positive_origins"].update((*series, origin) for origin, _ in positives)
                    group["distinct_region_episodes"].update((*series, query["query"], onset) for _, onset in positives)
    return {key: {name: len(val) if isinstance(val, set) else val for name, val in group.items()}
            for key, group in sorted(groups.items())}


def measure(mdcath_root, config_path, workers):
    start = perf_counter()
    config = json.loads(config_path.read_bytes())
    _, _, hashes = _load_parent()
    if (config["schema"] != SCHEMA or config["parent"]["source_sha256"] != hashes
            or config["parent"]["canonical_sha256"] != _digest(CANONICAL)):
        raise ValueError("label or split sources changed after freeze")

    def read(case):
        try:
            return _domain_rows(mdcath_root, case, config), None
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            return [], dict(system=case["system"], track=case["track"], detail=str(exc))

    rows, failures = [], []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for batch, problem in executor.map(read, config["domains"]):
            rows.extend(batch)
            if problem:
                failures.append(problem)
    source_files = [Path(__file__).resolve(), ROOT / "prism/data.py", ROOT / "prism/instability_data.py"]
    summary = summarize(rows)
    gate = config["coverage_gate"]
    for row in summary.values():
        row["coverage_gate_met"] = (row["positive_clusters"] >= gate["min_positive_clusters"]
                                    and row["distinct_region_episodes"] >= gate["min_distinct_region_episodes"])
    return dict(
        schema=SCHEMA, config_sha256=_digest(config_path),
        code_commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        source_sha256={str(path.relative_to(ROOT)): _digest(path) for path in source_files},
        freeze_failures=config["freeze_failures"], failures=failures, rows=rows, summary=summary,
        dssp_bytes_read=sum(row["dssp_bytes"] for row in rows),
        trajectories_without_seen_queries=sum(not row["queries"] for row in rows),
        workers=workers, elapsed_s=perf_counter() - start,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "measure"))
    parser.add_argument("--output", type=Path, default=DEST)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--retry-vlen", action="store_true", help="retry the frozen v1 with the corrected DSSP decoder")
    args = parser.parse_args()
    mdcath_root = Path(tomllib.loads((ROOT / "configs/local.toml").read_text())["paths"]["mdcath"])
    stem = f"mdcath_t07_coverage_v{2 if args.retry_vlen else 1}"
    config = args.output / f"{stem}_config.json"
    if args.action == "freeze":
        if args.retry_vlen:
            old_config = args.output / "mdcath_t07_coverage_v1_config.json"
            old_result = args.output / "mdcath_t07_coverage_v1_raw.json"
            protocol, failed = (json.loads(path.read_bytes()) for path in (old_config, old_result))
            if (failed["config_sha256"] != _digest(old_config) or failed["rows"] or not failed["failures"]
                    or {row["detail"] for row in failed["failures"]} != {"expected native single-byte DSSP class records"}):
                raise ValueError("not the recorded v1 variable-length string failure")
            protocol["retry"] = dict(config_sha256=_digest(old_config), failure_sha256=_digest(old_result),
                change="accept HDF5 variable-length ASCII, validate whole symbols, preserve byte class semantics",
                dssp_bytes="logical one-character label payload, excluding HDF5 storage overhead")
        else:
            protocol = freeze(mdcath_root)
        _write(config, protocol)
        print(config, _digest(config), flush=True)
        return
    raw = args.output / f"{stem}_raw.json"
    result = measure(mdcath_root, config, args.workers)
    _write(raw, result)
    print(raw, _digest(raw), flush=True)
    print(json.dumps({key: row for key, row in result["summary"].items() if key.endswith(":all")}, sort_keys=True))
    if result["freeze_failures"] or result["failures"]:
        raise SystemExit("T07 coverage contains recorded failures")


if __name__ == "__main__":
    main()
