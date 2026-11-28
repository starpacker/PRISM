"""Freeze new mdCATH development groups and evaluate existing T07 checkpoints."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib
import traceback

import h5py
import numpy as np

from prism.data import md_group, md_sequence
from scripts import v2_benchmark_mdcath_t07 as coverage
from scripts import v2_benchmark_mdcath_t07_controls as controls
from scripts import v2_benchmark_mdcath_t07_replica as replica
from scripts import v2_benchmark_mdcath_t07_volatility as volatility


TRACK = "validation_protein_expanded"
COHORT_SEED = 20261220
COUNT = 128
REPLICA = 3
VOLATILITY_FIT = "results/benchmark/mdcath_t07_volatility_v1.fit.json"
VOLATILITY_FIT_SHA = "8fd7a7f0928aefc4e579578c5b0dca8dff4e26528aeace52845a7b09bfe734fd"
VOLATILITY_CONFIG = "results/benchmark/mdcath_t07_volatility_v1.config.json"
HISTORICAL = (
    "mdcath_instability_cohort", "mdcath_projection_exploration_test", "mdcath_predictive_routing_test",
    "atom_alignment", "relational_confirmation", "regime_secondary_development", "smoke",
    "atlas_phase2_cohort", "atlas_phase4_registry", "atlas_phase5_pool",
)
DEVELOPMENT = (
    "results/v2/p3/mdcath_cohort_scale_config.json", "results/v2/p3/mdcath_event_selectability_config.json",
    "results/v2/p4/mdcath_t01_coarse_config.json", "results/benchmark/replay_v1.config.json",
    "results/benchmark/task_coverage_atlas_t02_t04_v2_config.json", "results/benchmark/atlas_multitask_protocol_v1.config.json",
)
SOURCE = (
    "scripts/v2_mdcath_t07_unseen_expansion.py", "scripts/v2_benchmark_mdcath_t07.py",
    "scripts/v2_benchmark_mdcath_t07_controls.py", "scripts/v2_benchmark_mdcath_t07_replica.py",
    "scripts/v2_benchmark_mdcath_t07_volatility.py", "scripts/v2_benchmark_atlas_controls.py",
    "scripts/v2_benchmark_fastfolding_transfer.py", "prism/data.py", "prism/instability_data.py",
    "prism/v2/dynamics.py", "prism/v2/streaming_memory.py", "prism/v2/volatility_memory.py", "prism/memory.py",
)


def choose_domains(canonical, excluded_groups, excluded_accessions, count):
    rows = [r for r in canonical if r["dataset"] == "mdCATH" and r["split"] == "validation"
            and 60 <= r["n_residues"] <= 300]
    rows.sort(key=lambda r: sha256(f"{COHORT_SEED}:{r['system']}".encode()).digest())
    chosen, groups, accessions = [], set(excluded_groups), set(excluded_accessions)
    for row in rows:
        accession = row["system"][:4].lower()
        if row["cluster"] in groups or accession in accessions:
            continue
        chosen.append(row)
        groups.add(row["cluster"])
        accessions.add(accession)
        if len(chosen) == count:
            return chosen
    raise ValueError("insufficient cluster- and accession-disjoint validation systems")


def registered_groups(document):
    if isinstance(document, dict):
        if "cluster" in document and isinstance(document["cluster"], str):
            yield document["cluster"]
        for value in document.values():
            yield from registered_groups(value)
    elif isinstance(document, list):
        for value in document:
            yield from registered_groups(value)


def exclusions(canonical, parents):
    groups = set()
    inventories = {}
    for name in HISTORICAL:
        path = f"data/splits/{name}.json"
        raw = coverage._reference_file(path)
        document = json.loads(raw)
        this = set(registered_groups(document))
        if name == "mdcath_instability_cohort":
            this.update(document["exclusions"])
        if name == "relational_confirmation" and len(this) != 120:
            raise ValueError("sealed confirmation inventory changed")
        parents[f"{coverage.REFERENCE_COMMIT}:{path}"] = sha256(raw).hexdigest()
        inventories[name] = len(this)
        groups.update(this)
    for name in DEVELOPMENT:
        path = coverage.ROOT / name
        this = set(registered_groups(json.loads(path.read_bytes())))
        if not this:
            raise ValueError(f"no cluster records in {name}")
        parents[name] = coverage._digest(path)
        inventories[name] = len(this)
        groups.update(this)
    accessions = {row["system"][:4].lower() for row in canonical if row["cluster"] in groups}
    # Exclude native PDB accessions across all groups in the canonical test fold too.
    accessions.update(row["system"][:4].lower() for row in canonical if row["split"] == "test")
    return groups, accessions, inventories


def static_domain(root, record):
    path = root / f"mdcath_dataset_{record['system']}.h5"
    identity = coverage._tag(path)
    with h5py.File(path, "r") as file:
        domain = md_group(file)
        if (domain.name.rsplit("/", 1)[-1] != record["system"] or domain.attrs["numResidues"] != record["n_residues"]
                or sha256(md_sequence(domain).encode()).hexdigest() != record["seq_hash"]):
            raise ValueError(f"static sequence mismatch for {record['system']}")
        reference_sha = sha256(domain["pdbProteinAtoms"][()]).hexdigest()
        queries = coverage._reference_regions(domain)
    if coverage._tag(path) != identity:
        raise ValueError(f"source changed during static reference read for {record['system']}")
    return dict(record, track=TRACK, replicas=[REPLICA], file=path.name, queries=queries,
                reference_pdb_sha256=reference_sha, file_stat=identity)


def load_models(protocol, parents):
    rollout, direct, climatology = replica.load_checkpoint(protocol, parents)
    path = coverage.ROOT / VOLATILITY_FIT
    fit = json.loads(path.read_bytes())
    config = json.loads((coverage.ROOT / VOLATILITY_CONFIG).read_bytes())
    if (coverage._digest(path) != VOLATILITY_FIT_SHA
            or coverage._digest(coverage.ROOT / VOLATILITY_CONFIG) != fit["config_sha256"]
            or not all(config["parents"].get(name) == digest for name, digest in parents.items())):
        raise ValueError("volatility checkpoint provenance changed")
    parents.update({VOLATILITY_FIT: VOLATILITY_FIT_SHA, VOLATILITY_CONFIG: fit["config_sha256"]})
    models = {}
    for key, arms in fit["models"].items():
        temp, code = key.split(":")
        models[int(temp), code] = {k: volatility.restore_state(v) for k, v in arms.items() if k != volatility.BASE}
    return rollout, direct, climatology, models


def freeze(root, workers):
    protocol, _, parents = controls.load_inputs()
    load_models(protocol, parents)
    canonical = json.loads(coverage.CANONICAL.read_bytes())["systems"]
    parents["data/splits/global_canonical.json"] = coverage._digest(coverage.CANONICAL)
    groups, accessions, inventories = exclusions(canonical, parents)
    rows = choose_domains(canonical, groups, accessions, COUNT)
    if any(row["cluster"] in set.union(*(set(v) for v in protocol["groups"].values())) for row in rows):
        raise ValueError("new evaluation intersects a frozen T07 training or development group")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        domains = list(pool.map(lambda row: static_domain(root, row), rows))
    return dict(schema="prism-mdcath-t07-unseen-expansion-v1", track=TRACK, split="canonical validation", replicas=[REPLICA],
        cohort_seed=COHORT_SEED, n_clusters=COUNT, selection="rank by SHA256(seed:system), one per cluster and PDB accession, 60-300 residues; no replacement after freeze",
        exclusion_inventories=inventories, excluded_groups=len(groups), excluded_accessions=len(accessions), parents=parents,
        rule="exclude registered cluster IDs and their PDB accessions, and every canonical test PDB accession",
        code_commit=subprocess.check_output(["git", "-C", str(coverage.ROOT), "rev-parse", "HEAD"], text=True).strip(),
        source_sha256={name: coverage._digest(coverage.ROOT / name) for name in SOURCE}, models_refitted=False,
        primary_contrast="target_stream2_refined minus target_var3, paired cluster-macro Brier per temperature",
        secondary_contrasts="unchanged archived VAR, direct HGB, climatology, volatility models and paired comparisons",
        scoring="mean per-seed Brier, then equal weights per protein and cluster; 5000 paired cluster bootstrap draws, pointwise 95%",
        samples_per_seed=controls.SAMPLES, seeds=controls.SEEDS, bootstrap_seed=controls.scoring.BOOTSTRAP_SEED,
        domains=domains, **{k:protocol[k] for k in ("temperatures", "max_frames", "history_ns", "stride_ns", "horizon_ns",
                                                   "validation_origins", "label", "metric", "coverage_gate")})


def prefix_frames(dataset, starts, width, horizon, max_frames):
    starts = np.asarray(starts, dtype=int)
    if width <= 0 or np.any(starts < width - 1) or np.any(np.diff(starts) <= 0):
        raise ValueError("invalid prefix origin grid")
    complete = starts[starts + horizon < min(max_frames, dataset.shape[0])]
    indices = complete[:, None] - width + 1 + np.arange(width)
    frames, positions = np.unique(indices.ravel(), return_inverse=True)
    dssp = dataset[frames]
    if not np.isin(dssp, coverage.DSSP_SYMBOLS).all():
        raise ValueError("invalid native prefix DSSP class")
    return complete, positions.reshape(indices.shape), dssp.astype("S1", copy=False)


def native_prefixes(root, config, case):
    path = root / case["file"]
    if coverage._tag(path) != case["file_stat"]:
        raise ValueError(f"source fingerprint changed for {case['system']}")
    width, horizon = coverage.window_grid(config)
    records = []
    with h5py.File(path, "r") as file:
        domain = md_group(file)
        if sha256(domain["pdbProteinAtoms"][()]).hexdigest() != case["reference_pdb_sha256"]:
            raise ValueError("static reference no longer matches the frozen region")
        for temp in config["temperatures"]:
            trace = domain[str(temp)][str(REPLICA)]
            array = trace["dssp"]
            if array.shape != (trace.attrs["numFrames"], case["n_residues"]):
                raise ValueError("DSSP residue or frame identity changed")
            starts, ix, codes = prefix_frames(array, config["validation_origins"], width, horizon, config["max_frames"])
            for region in case["queries"]:
                if region["heldout_query"]:
                    continue
                histories = coverage.regional_loss(codes, region)[ix]
                for origin, history in zip(starts, histories, strict=True):
                    if history[-1] < coverage.THRESHOLD:
                        records.append(dict(track=TRACK, cluster=case["cluster"], system=case["system"], temperature_k=temp,
                            replica=REPLICA, query=region["query"], kind=region["code"], region_size=len(region["residues"]),
                            origin=int(origin), history=history.tolist()))
    return records


def forecasts(prefixes, models, config, timings):
    rollout, direct, climatology, variable = models
    _, horizon = coverage.window_grid(config)
    groups = defaultdict(list)
    for row in prefixes:
        groups[row["temperature_k"], row["kind"], row["region_size"]].append(row)
    predicted = {}
    for (temp, code, size), group in sorted(groups.items()):
        for start in range(0, len(group), 128):
            chunk = group[start:start+128]
            history = np.asarray([row["history"] for row in chunk])
            keys = [volatility.window_identity(row) for row in chunk]
            controls_out = controls.forecast(history, size, code, temp, keys, horizon=horizon, rollout=rollout,
                                            direct=direct, climatology=climatology, timings=timings)
            variable_out = volatility.forecast(history, size, keys, variable[temp, code], horizon, timings)
            for i, key in enumerate(keys):
                if key in predicted:
                    raise ValueError("duplicate T07 expansion prefix identity")
                predicted[key] = {k:p[i].tolist() for k,p in (controls_out | variable_out).items()}
    return predicted


def score(root, config, dirs, prefixes, predictions, workers):
    by_key = {volatility.window_identity(row): row for row in prefixes}
    outcomes, scored = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for domain_rows in pool.map(lambda case: coverage._domain_rows(root, case, config), dirs):
            for series in domain_rows:
                outcomes.append(series)
                identity = tuple(series[k] for k in controls.IDENTITY)
                for query in series["queries"]:
                    onsets = dict(query["positive_onset_frames"])
                    for origin in query["eligible_origins"]:
                        key = (*identity, query["query"], origin)
                        row = by_key.pop(key)
                        probabilities = predictions[key]
                        loss = {k:float(np.mean((np.asarray(p) - (origin in onsets))**2)) for k,p in probabilities.items()}
                        scored.append(dict(row, family="T07", event_lead=onsets[origin]-origin if origin in onsets else None,
                                           probabilities=probabilities, scores=loss))
    expected = {(c["system"], t) for c in dirs for t in config["temperatures"]}
    if by_key or len(scored) != len(predictions) or len(outcomes) != len(expected) or {
        (r["system"], r["temperature_k"]) for r in outcomes} != expected:
        raise ValueError("native truth and prefix inventories differ")
    counts = coverage.summarize(outcomes)
    gate = config["coverage_gate"]
    for row in counts.values():
        row["coverage_gate_met"] = (row["positive_clusters"] >= gate["min_positive_clusters"]
                                    and row["distinct_region_episodes"] >= gate["min_distinct_region_episodes"])
    return outcomes, counts, scored


def dump_gzip(path, rows):
    with path.open("xb") as stream, gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as writer:
        writer.write(json.dumps(rows, allow_nan=False, separators=(",", ":")).encode())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze","evaluate"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args()
    paths = {key:args.out.with_suffix(suffix) for key,suffix in (("config",".config.json"), ("prefix",".prefix.json.gz"),
        ("forecast",".forecast.json.gz"),
        ("coverage",".coverage.json"), ("raw",".raw.json.gz"), ("replay",".replay.json"), ("summary",".summary.json"),
        ("failure",".failure.json"))}
    root = Path(tomllib.loads((coverage.ROOT / "configs/local.toml").read_text())["paths"]["mdcath"])
    started = perf_counter()
    if args.action == "freeze":
        config = freeze(root, args.workers)
        config["freeze_seconds"] = perf_counter() - started
        coverage._write(paths["config"], config)
        print("frozen", len(config["domains"]), coverage._digest(paths["config"]), flush=True)
        return
    if any(path.exists() for key,path in paths.items() if key != "config"):
        raise FileExistsError(args.out)
    config = json.loads(paths["config"].read_bytes())
    cfg_sha = coverage._digest(paths["config"])
    timings = defaultdict(float)
    try:
        current, _, parents = controls.load_inputs()
        models = load_models(current, parents)
        if (any(config["source_sha256"].get(name) != coverage._digest(coverage.ROOT / name) for name in SOURCE)
                or any(config["parents"].get(k) != h for k,h in parents.items()) or config["track"] != TRACK
                or config["parents"].get("data/splits/global_canonical.json") != coverage._digest(coverage.CANONICAL)
                or len(config["domains"]) != config["n_clusters"] or config["models_refitted"]):
            raise ValueError("evaluation code, checkpoint or track differs from the freeze")
        tick = perf_counter()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            prefixes = [row for chunk in pool.map(lambda c: native_prefixes(root, config, c), config["domains"]) for row in chunk]
        timings["native_prefixes_wall_s"] = perf_counter() - tick
        dump_gzip(paths["prefix"], prefixes)
        tick = perf_counter()
        predicted = forecasts(prefixes, models, config, timings)
        timings["all_inference_wall_s"] = perf_counter() - tick
        dump_gzip(paths["forecast"], [dict(window=key, probabilities=p) for key, p in predicted.items()])
        print("scoring", len(predicted), "predictions sealed before native outcome access", flush=True)
        tick = perf_counter()
        outcomes, counts, rows = score(root, config, config["domains"], prefixes, predicted, args.workers)
        timings["native_label_scoring_wall_s"] = perf_counter() - tick
        coverage._write(paths["coverage"], dict(config_sha256=cfg_sha, rows=outcomes, summary=counts))
        dump_gzip(paths["raw"], rows)
        summary = volatility.summarize(rows, counts, config["temperatures"], TRACK)
        # Reconstruct models and forecasts with only saved lawful prefixes, independently of truth.
        current, _, parents = controls.load_inputs()
        restored = load_models(current, parents)
        with gzip.open(paths["prefix"], "rt") as stream:
            reloaded = json.load(stream)
        tick = perf_counter()
        replayed = forecasts(reloaded, restored, config, defaultdict(float))
        with gzip.open(paths["forecast"], "rt") as stream:
            saved = {tuple(row["window"]):row["probabilities"] for row in json.load(stream)}
        if replayed != saved or saved != predicted:
            raise ValueError("reloaded checkpoints and prefix-only forecast replay disagree")
        timings["replay_wall_s"] = perf_counter() - tick
        coverage._write(paths["replay"], dict(config_sha256=cfg_sha, prefix_sha256=coverage._digest(paths["prefix"]),
            windows=len(replayed), probabilities=sum(len(p) for arms in replayed.values() for p in arms.values()), max_delta=0.))
        digests = {f"{key}_sha256":coverage._digest(paths[key]) for key in ("config","prefix","forecast","coverage","raw","replay")}
        coverage._write(paths["summary"], dict(**digests, elapsed_s=perf_counter()-started, workers=args.workers,
            timings_s=dict(timings), training_seconds=0, failures=[], by_temperature=summary))
        for temp, panel in summary.items():
            print(temp, panel["coverage"], panel["paired"]["target_stream2_refined-target_var3"], flush=True)
    except Exception:
        coverage._write(paths["failure"], dict(config_sha256=cfg_sha, elapsed_s=perf_counter()-started,
                                               timings_s=dict(timings), error=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
