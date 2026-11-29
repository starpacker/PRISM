"""Test the frozen T16 event on an additional native mdCATH development cohort."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import h5py

from prism import data
from prism.instability_data import backbone
from scripts import v2_mdcath_t07_unseen_expansion as exclusion
from scripts import v3_mdcath_t16_unfolding as original


io = original.io
DEST = original.DEST.with_name("mdcath_v3_t16_unfolding_expansion_v1")
CONFIG, TRAIN, DEVELOPMENT, LABELS, SUMMARY, AUDIT = (DEST / name for name in (
    "config.json", "train.json.gz", "development.json.gz", "labels.json.gz", "summary.json", "audit.json"))
CANONICAL = Path("data/splits/global_canonical.json")
EXTRA = (Path("results/benchmark/mdcath_t07_unseen_expansion_v1.config.json"),
         Path("results/benchmark/mdcath_neural_physical_transfer_v1/config.json"))
SEED = 2611291601
SIZES = dict(fit=192, calibration=128, unseen=192)


def metadata(root, row, replicas):
    """Only topology, identities and source metadata enter cohort construction."""
    source = root / f'mdcath_dataset_{row["system"]}.h5'
    before = original.file_tag(source)
    with h5py.File(source, "r") as handle:
        group = data.md_group(handle)
        if (group.name.strip("/") != row["system"] or group.attrs["numResidues"] != row["n_residues"]
                or sha256(data.md_sequence(group).encode()).hexdigest() != row["seq_hash"]):
            raise ValueError("mdCATH source does not match its canonical identity")
        atom_ids = backbone(group)
        records = data.mdcath_pdb_records(group)
        keys = data.md_residue_keys(records)
        oxygen = {key for key, line in zip(keys, records, strict=True) if line[12:16].strip() in ("O", "OT1")}
        if oxygen != set(keys):
            raise ValueError("missing a named DSSP oxygen")
        for replica in replicas:
            trace = group["450"][str(replica)]
            shapes = trace["coords"].shape, trace["dssp"].shape, trace["gyrationRadius"].shape
            frames = int(trace.attrs["numFrames"])
            if (shapes != ((frames, len(records), 3), (frames, len(atom_ids)), (frames,))
                    or trace["coords"].attrs["unit"] != "Angstrom"
                    or trace["gyrationRadius"].attrs["unit"] != "nm"):
                raise ValueError("physical arrays disagree with the fixed native grid")
    if original.file_tag(source) != before:
        raise ValueError("mdCATH source changed during metadata-only registration")
    return row | dict(file=source.name, file_stat=before, backbone=atom_ids.tolist())


def choose(canonical, root, groups, accessions, split, count, replicas):
    possible = [r for r in canonical if r["dataset"] == "mdCATH" and r["split"] == split
                and 60 <= r["n_residues"] <= 300]
    order = sorted(possible, key=lambda row: sha256(f'{SEED}/{split}/{row["system"]}'.encode()).digest())
    chosen, skipped = [], []
    for row in order:
        accession = row["system"][:4].lower()
        if row["cluster"] in groups or accession in accessions:
            continue
        try:
            chosen.append(metadata(root, row, replicas))
        except (OSError, ValueError, KeyError) as error:
            skipped.append(dict(system=row["system"], reason=str(error)))
            continue
        groups.add(row["cluster"])
        accessions.add(accession)
        if len(chosen) == count:
            return chosen, skipped
    raise ValueError(f"insufficient readable {split} domains for the frozen expansion size {count}")


def freeze():
    if CONFIG.exists():
        raise FileExistsError(CONFIG)
    pilot, root, _ = original.registered()
    io.committed(original.CONFIG, original.SUMMARY, original.AUDIT)
    canonical = json.loads(CANONICAL.read_bytes())["systems"]
    parents = {}
    groups, accessions, inventories = exclusion.exclusions(canonical, parents)
    for path in EXTRA:
        groups.update(exclusion.registered_groups(json.loads(path.read_bytes())))
    accessions.update(r["system"][:4].lower() for r in canonical if r["cluster"] in groups)
    fitting, unresolved = choose(canonical, root, groups, accessions, "train", SIZES["fit"], (0, 1, 2, 4))
    calibration, skipped_cal = choose(canonical, root, groups, accessions, "train", SIZES["calibration"], (0, 1, 2))
    unseen, skipped_unseen = choose(canonical, root, groups, accessions, "validation", SIZES["unseen"], (4,))
    rows = {key: values for key, values in (("fit", fitting), ("calibration", calibration), ("unseen", unseen))}
    sides = (Path(__file__), Path(exclusion.__file__), CANONICAL, original.CONFIG, original.SUMMARY,
             original.AUDIT, *EXTRA)
    sources = {str(p.resolve().relative_to(Path.cwd())): io.DIGEST(p) for p in sides}
    bounds = ("task", "metric", "stride_ns", "observed_frames", "origins", "horizons", "primary",
              "event_thresholds", "native_thresholds", "dwell_frames", "minimum_event_clusters")
    io.WRITE(CONFIG, dict(**{k: pilot[k] for k in bounds}, base_commit=io.support.git("rev-parse", "HEAD"),
        seed=SEED, sources=sources, exclusion_sources=parents, exclusion_inventory_counts=inventories,
        temperatures=[450], sizes=SIZES, roster=rows,
        topology_unavailable=unresolved+skipped_cal+skipped_unseen,
        replicas=dict(fit=[0, 1, 2], calibration=[0, 1, 2], unseen=[4], replica4=[4]),
        scope="Independent T16 coverage expansion using the unchanged pilot physical ontology, start risk "
              "and event boundaries, timing, censoring and event-cluster gates. Select extra canonical groups "
              "by hash order and metadata availability. The same added fitting proteins supply independent "
              "R4; sequence and PDB accession are disjoint for unseen and calibration. No outcomes are read "
              "until the additional roster is frozen. Historically registered test accessions and relational "
              "confirmation remain excluded."))


def registered():
    cfg = json.loads(CONFIG.read_bytes())
    pilot, root, _ = original.registered()
    if any(io.DIGEST(Path(p)) != value for p, value in cfg["sources"].items()):
        raise ValueError("a frozen expansion source changed")
    for name, digest in cfg["exclusion_sources"].items():
        if ":" not in name and io.DIGEST(Path(name)) != digest:
            raise ValueError("a historical exclusion inventory changed")
    keys = ("task", "metric", "stride_ns", "observed_frames", "origins", "horizons", "primary",
            "event_thresholds", "native_thresholds", "dwell_frames", "minimum_event_clusters")
    if any(cfg[k] != pilot[k] for k in keys):
        raise ValueError("T16 expansion must retain the primary event and risk contract")
    return cfg, root


def collect(cfg, root, stage, workers):
    arms = ("fit", "calibration") if stage == "train" else ("unseen", "replica4")
    jobs = []
    for track in arms:
        replicas = cfg["replicas"][track]
        for case in cfg["roster"]["fit" if track == "replica4" else track]:
            meta = {k: case[k] for k in ("file", "file_stat", "cluster")}
            identity = dict(**meta, track=track, identity=case["system"], replicas=replicas)
            jobs.append((cfg, root, case, identity))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result = list(pool.map(original.read_one, jobs))
    return [row for row, _ in result], sum(t for _, t in result)


def project(stage, workers):
    cfg, root = registered()
    io.committed(CONFIG)
    start = perf_counter()
    rows, worker_s = collect(cfg, root, stage, workers)
    io.seal(TRAIN if stage == "train" else DEVELOPMENT, dict(
        config=io.DIGEST(CONFIG), rows=rows, wall_s=perf_counter()-start, worker_s=worker_s))


def read():
    read_paths = TRAIN, DEVELOPMENT
    io.committed(CONFIG, *read_paths)
    packets = [io.READZ(p) for p in read_paths]
    if any(p["config"] != io.DIGEST(CONFIG) for p in packets):
        raise ValueError("T16 expansion projections do not use the frozen cohort")
    return packets


def score():
    cfg, _ = registered()
    sources = read()
    start = perf_counter()
    rows = [r for p in sources for r in p["rows"]]
    labels = original.compiled_labels(cfg, rows)
    io.seal(LABELS, dict(config=io.DIGEST(CONFIG), rows=labels))
    io.WRITE(SUMMARY, original.summarize(cfg, labels, rows) | dict(
        label_sha256=io.DIGEST(LABELS), parents=[io.DIGEST(path) for path in (TRAIN, DEVELOPMENT)],
        wall_s=perf_counter()-start))


def verify(workers):
    cfg, root = registered()
    packets = read()
    start = perf_counter()
    trajectories = []
    for stage, p in zip(original.STAGES, packets, strict=True):
        rebuilt, _ = collect(cfg, root, stage, workers)
        if rebuilt != p["rows"]:
            raise ValueError("T16 additional native physical paths failed replay")
        trajectories.extend(rebuilt)
    labels = original.compiled_labels(cfg, trajectories)
    saved = io.READZ(LABELS)
    summary = json.loads(SUMMARY.read_bytes())
    if saved["rows"] != labels or any(
            summary[k] != v for k, v in original.summarize(cfg, labels, trajectories).items()):
        raise ValueError("T16 additional native risk records failed replay")
    state = Counter((r["track"], r["replica"]) for p in trajectories for r in p["trajectories"])
    io.WRITE(AUDIT, dict(exact=True, labels=len(labels), trajectories=sum(state.values()), roster=[
        dict(track=a, replica=b, trajectories=n) for (a, b), n in sorted(state.items())],
        physical_frames=sum(r["frames"] for p in trajectories for r in p["trajectories"]),
        wall_s=perf_counter()-start))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", *original.STAGES, "score", "verify"))
    parser.add_argument("--workers", type=int, default=22)
    args = parser.parse_args()
    if args.stage in original.STAGES:
        project(args.stage, args.workers)
    elif args.stage == "verify":
        verify(args.workers)
    else:
        globals()[args.stage]()


if __name__ == "__main__":
    main()
