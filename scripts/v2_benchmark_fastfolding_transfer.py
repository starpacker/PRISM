"""Train distance dynamics on ATLAS, then evaluate clock-verified FastFolding prefixes."""

from argparse import ArgumentParser
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
import tomllib
import traceback

from Bio.SeqUtils import seq1
import numpy as np

from prism import data
from prism.v2 import atlas
from prism.v2.benchmark_scores import _mean_crps
from prism.v2.dynamics import TokenDynamics, generate_batch
from prism.v2.fastfolding_audit import _pdb_atom_keys
from prism.v2.multistep_memory import refine_streaming
from prism.v2.streaming_memory import StreamingMemory
from prism.v2.volatility_memory import VolatilityMemory, fit_volatility_noise
from scripts import v2_benchmark_atlas_contact_memory as memory
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_fastfolding_linked_distance as linked
from scripts.v2_fastfolding_clock_link import _check_file_records, _record
from scripts.v2_score_fastfolding_persistence import _by_case


FOLDING = linked.OUT / "fastfolding_t01_expanded_v1" / linked.STEM
COVERAGE_SHA = "34d94cb0d7ce7b4cf2bdc167bcd894789b8eea60620fd5f0c32a6d6dc7f06382"
PERSISTENCE_SHA = "6173f27246886e25cc285d07d7b9dcdc8e3761f610f8bfd9deadc8f2a5974041"
LEADS = (1, 2, 4, 8, 16, 40, 80)
HALF_LIFE_NS = 1.0
VOLATILITY_SEEDS = (20261212, 20261213)
VOLATILITY_PAIRS = 16
VOLATILITY_ITERATIONS = 32
TRANSFER_CHECKPOINT = coverage.DEST / "fastfolding_t01_atlas_transfer_v1"


def load_protocol():
    path = FOLDING.with_suffix(".json")
    atlas_path = controls.FROZEN_CONFIG
    cohort_sha, ff_sha = (coverage._digest(p) for p in (atlas_path, path))
    source, target = (json.loads(p.read_bytes()) for p in (atlas_path, path))
    if cohort_sha != controls.FROZEN_CONFIG_HASH or ff_sha != COVERAGE_SHA:
        raise ValueError("frozen ATLAS or FastFolding cohort changed")
    _check_file_records([target["config"]])
    ff = json.loads(Path(target["config"]["path"]).read_bytes())
    stride = ff["step_ps"] / 1000
    width = 1 + round(ff["observation_ns"] / stride)
    horizon = round(ff["forecast_ns"] / stride)
    if (ff["schema"] != "prism-fastfolding-t01-linked-expanded-v1" or (width, horizon, stride) != (11, 80, .2)
            or len(ff["target_pair_fractions"]) != 2
            or not np.isclose((width - 1) * stride, ff["observation_ns"])
            or not np.isclose(horizon * stride, ff["forecast_ns"])):
        raise ValueError("the certified distance task grid changed")
    training = [{k: v for k, v in row.items() if k != "queries"} for row in source["cases"] if row["track"] == "train"]
    canon = coverage.ROOT / "data/splits/global_canonical.json"
    split = json.loads(canon.read_bytes())
    atlas_rows = {row["system"]: row for row in split["systems"] if row["dataset"] == "ATLAS"}
    if (len(training) != len({row["cluster"] for row in training})
            or any(row["replica"] != 1 or atlas_rows[row["system"]]["split"] != "train"
                   or any(atlas_rows[row["system"]][k] != row[k] for k in ("cluster", "seq_hash")) for row in training)):
        raise ValueError("training must use only the frozen grouped ATLAS train R1 sources")
    parents = {str(p.relative_to(coverage.ROOT)): h for p, h in ((atlas_path, cohort_sha), (path, ff_sha),
                                                                 (canon, coverage._digest(canon)))}
    return training, ff, target, width, horizon, stride, parents


def screen_training(training, atlas_root, runs, groups):
    """Compare static sequences before any fitting or future label access."""
    _check_file_records([run["raw_reference_pdb"] for run in runs])
    folding = {}
    for run in runs:
        content = Path(run["raw_reference_pdb"]["path"]).read_bytes()
        seq = "".join(seq1(name.decode("ascii")) for _, name, atom, *_ in _pdb_atom_keys(content) if atom == b"CA")
        group = run["protein_group"]
        if not seq or "X" in seq or folding.setdefault(group, seq) != seq:
            raise ValueError("the FastFolding source groups disagree on their static sequences")
    source = {}
    for row in training:
        path = atlas_root / row["pdb"]
        seq = "".join(seq1(r.name) for r in data.atlas_topology(path).residues)
        if sha256(seq.encode()).hexdigest() != row["seq_hash"] or coverage._digest(path) != row["pdb_sha256"]:
            raise ValueError("the ATLAS training topology changed")
        source[row["system"]] = seq
    binary = groups["mmseqs"]
    options = ["--cov-mode", "0", "-c", str(groups["coverage"]), "--min-seq-id", str(groups["identity"]),
               "--max-seqs", str(len(folding) + len(source)), "-s", "7.0", "--threads", "1",
               "--format-output", "query,target,pident,qcov,tcov,evalue"]
    with TemporaryDirectory(prefix="prism-t01-seqs-") as scratch:
        for name, table in (("atlas", source), ("fastfolding", folding)):
            (Path(scratch) / f"{name}.fasta").write_text("".join(f">{k}\n{v}\n" for k, v in table.items()))
        subprocess.run([binary, "easy-search", "atlas.fasta", "fastfolding.fasta", "hits.tsv", "tmp", *options],
                       cwd=scratch, check=True, stdout=subprocess.DEVNULL)
        hits = (Path(scratch) / "hits.tsv").read_text()
    excluded = {line.split("\t", 1)[0] for line in hits.splitlines()}
    exact = [(name, group) for name, seq in source.items() for group, other in folding.items()
             if seq in other or other in seq or name.split("_", 1)[0].lower() == group.lower()]
    excluded.update(name for name, _ in exact)
    accepted = [row for row in training if row["system"] not in excluded]
    if not accepted:
        raise ValueError("no ATLAS training protein passed the frozen cross-source screen")
    report = dict(mmseqs_version=subprocess.check_output([binary, "version"], text=True).strip(), options=options,
                  hits_tsv=hits, exact_substring_or_pdb_matches=exact, excluded=sorted(excluded),
                  folding_sequence_sha256={k: sha256(v.encode()).hexdigest() for k, v in folding.items()})
    return accepted, report


def fit_models(training, atlas_root, fractions, width, horizon, stride, timings, *, volatility=False):
    blocks = []
    for row in training:
        start = perf_counter()
        pdb, xtc = atlas_root / row["pdb"], atlas_root / row["xtc"]
        if coverage._digest(pdb) != row["pdb_sha256"] or coverage._tag(xtc) != row["xtc_stat"]:
            raise ValueError("ATLAS training sources changed since the freeze")
        replica = data.inspect_atlas(pdb, row["replica"])
        hop = round(stride / replica.dt_ns)
        if not np.isclose(hop * replica.dt_ns, stride, atol=1e-8, rtol=0):
            raise ValueError("the ATLAS trajectory does not share the frozen physical clock")
        structure = atlas.build_structure(replica, np.arange(0, replica.n_frames, hop))
        ca = np.flatnonzero(structure.atom_name == "CA")
        if len(ca) != len(replica.sequence) or coverage._tag(xtc) != row["xtc_stat"]:
            raise ValueError("C-alpha identities or trajectory provenance changed")
        i, j = ca[np.asarray(linked._pairs(len(ca), fractions))].T
        distance = np.linalg.norm(structure.xyz_nm[:, i] - structure.xyz_nm[:, j], axis=-1)
        if not np.isfinite(distance).all() or np.any(distance <= 0):
            raise ValueError("invalid training distances")
        starts = np.arange(0, len(distance) - width - horizon + 1, controls.FIT_HOP)
        if not len(starts):
            raise ValueError("no ATLAS window has the frozen observation and forecast lengths")
        blocks.append(np.log(distance)[starts[:, None] + np.arange(width + horizon)])
        timings["train_projection_s"] += perf_counter() - start
    series = np.concatenate(blocks)
    models, diagnostics = [], []
    for idx in range(series.shape[-1]):
        history, future = series[:, :width, idx:idx+1], series[:, width:, idx:idx+1]
        start = perf_counter()
        lag1 = TokenDynamics.fit(history[:, -1:], future, ridge=controls.RIDGE)
        lag_full = TokenDynamics.fit(history, future, ridge=controls.RIDGE)
        stream = StreamingMemory.fit(history, future, half_life_ns=HALF_LIFE_NS, stride_ns=stride, ridge=controls.RIDGE)
        refined, info = refine_streaming(stream, history, future, leads=LEADS, maxiter=70)
        timings["fit_dynamics_s"] += perf_counter() - start
        arms = dict(var1=lag1, var11=lag_full, stream2=stream, stream2_refined=refined)
        if volatility:
            info["volatility"] = {}
            for seed in VOLATILITY_SEEDS:
                start = perf_counter()
                result, trace = fit_volatility_noise(stream, history, future, path_leads=LEADS,
                    pairs=VOLATILITY_PAIRS, seed=seed, maxiter=VOLATILITY_ITERATIONS)
                arms.update({f"{name}_{seed}": model for name, model in result.items()})
                info["volatility"][str(seed)] = trace
                timings[f"fit_volatility_{seed}_s"] += perf_counter() - start
        models.append(arms)
        diagnostics.append(info)
    return models, diagnostics, len(series)


def predict_prefix(row, models, *, width, horizon):
    init = np.asarray(row["observed_nm"], dtype=float)
    if init.shape != (width, len(models)) or not np.isfinite(init).all() or np.any(init <= 0):
        raise ValueError("invalid clock-registered distance prefix")
    result = []
    for target, choices in enumerate(models):
        prediction = {"persistence": [np.full((1, horizon), init[-1, target])]}
        z = np.log(init[None, :, target:target+1])
        key = int.from_bytes(sha256(f'{row["case_id"]}:{target}'.encode()).digest()[:4], "little")
        for name, model in choices.items():
            paths = []
            for seed in controls.SEEDS:
                noise = np.random.default_rng(np.random.SeedSequence([seed, key])).normal(
                    size=(1, controls.ROLLOUT_SAMPLES, horizon, 1))
                generated = (generate_batch(model, z[:, -model.history:], noise) if isinstance(model, TokenDynamics)
                             else model.generate_batch(z, noise))
                values = np.exp(generated[0, ..., 0])
                if not np.isfinite(values).all() or np.any(values <= 0):
                    raise ValueError("nonfinite predicted distance paths")
                paths.append(values)
            prediction[name] = paths
        result.append(prediction)
    return result


def evaluate(document, ff, models, width, horizon, timings):
    _check_file_records([document["prefix"]])
    prefix = json.loads(Path(document["prefix"]["path"]).read_bytes())
    valid = _by_case([row for row in document["windows"] if not row["failures"]])
    past = _by_case(prefix["rows"])
    step = ff["step_ps"]
    if (prefix["config"] != document["config"] or prefix["unit"] != "nm"
            or prefix["relative_times_ps"] != [t * step for t in range(1 - width, 1)] or set(past) != set(valid)):
        raise ValueError("the permitted prefixes differ from the frozen windows")
    start = perf_counter()
    predicted = {key: predict_prefix(row, models, width=width, horizon=horizon) for key, row in past.items()}
    timings["rollout_all_arms_s"] += perf_counter() - start

    # Reference futures and their derived persistence scores are opened only after generation.
    start = perf_counter()
    _check_file_records([document["truth"]])
    truth = json.loads(Path(document["truth"]["path"]).read_bytes())
    labels = _by_case(truth["rows"])
    path = FOLDING.with_suffix(".persistence.json")
    if coverage._digest(path) != PERSISTENCE_SHA:
        raise ValueError("the archived persistence control changed")
    persisted = _by_case(json.loads(path.read_bytes())["window_scores"])
    if (truth["config"] != document["config"] or truth["unit"] != "nm"
            or truth["relative_times_ps"] != [t * step for t in range(1, horizon + 1)]
            or set(labels) != set(past) or set(persisted) != set(past)):
        raise ValueError("the evaluator labels differ from the permitted window identities")
    rows = []
    for case, predictions in predicted.items():
        future = np.asarray(labels[case]["future_nm"], dtype=float)
        if future.shape != (horizon, len(models)) or not np.isfinite(future).all():
            raise ValueError("invalid frozen distance reference")
        for idx, arms in enumerate(predictions):
            scores = {name: [_mean_crps(paths, future[:, idx]) for paths in samples] for name, samples in arms.items()}
            if not np.isclose(scores["persistence"][0], persisted[case]["crps_nm_by_target"][idx], atol=1e-12, rtol=0):
                raise ValueError("the transferred score differs from the archived persistence score")
            rows.append(dict(case_id=case, source=valid[case]["run_directory_name"],
                group=valid[case]["protein_group"], target=idx, scores_nm=scores))
    timings["reference_read_and_score_s"] += perf_counter() - start
    return rows


def summarize(rows):
    by_source = defaultdict(lambda: defaultdict(list))
    groups = {}
    for row in rows:
        name = row["source"]
        if groups.setdefault(name, row["group"]) != row["group"]:
            raise ValueError("a FastFolding source cannot belong to more than one protein group")
        for arm, scores in row["scores_nm"].items():
            by_source[name][arm].append(float(np.mean(scores)))
    source_scores = {name: {arm: float(np.mean(values)) for arm, values in scores.items()} for name, scores in by_source.items()}
    group_scores = {g: {arm: float(np.mean([s[arm] for name, s in source_scores.items() if groups[name] == g]))
                        for arm in rows[0]["scores_nm"]} for g in sorted(set(groups.values()))}
    overall = {arm: float(np.mean([scores[arm] for scores in group_scores.values()])) for arm in rows[0]["scores_nm"]}
    return dict(per_source=source_scores, per_protein=group_scores, equal_protein_mean=overall)


def archive_state(model):
    if not isinstance(model, VolatilityMemory):
        return memory.serialized_state(model)
    return dict(memory.serialized_state(model.base), persistent_scalars=model.cached_scalars,
                volatility=dict(coefficients=model.coefficients, reference_power=model.reference_power, rolling=model.rolling))


def restore_state(state):
    arrays = {name: np.asarray(state[name]) for name in ("mean", "scale", "coef", "noise")}
    transition = TokenDynamics(state["history"], **arrays, ridge=state["ridge"])
    if "decays" not in state:
        return transition
    model = StreamingMemory(transition, state["observed_frames"], state["decays"][0])
    return VolatilityMemory(model, **state["volatility"]) if "volatility" in state else model


def verify_scores(actual, expected):
    by_window = {(row["case_id"], row["target"]): row for row in expected}
    if len(by_window) != len(expected) or len(actual) != len(expected):
        raise ValueError("transfer results do not cover unique registered distance queries")
    count, delta = 0, 0.
    for row in actual:
        prior = by_window.pop((row["case_id"], row["target"]))
        if (row["source"], row["group"]) != (prior["source"], prior["group"]):
            raise ValueError("transfer score belongs to a different source or protein group")
        for name, scores in prior["scores_nm"].items():
            replay = np.asarray(row["scores_nm"][name])
            if replay.shape != np.shape(scores):
                raise ValueError("replay changed the registered seed budget")
            delta = max(delta, float(np.max(np.abs(replay - scores))))
            count += len(scores)
    if by_window or delta > 1e-12:
        raise ValueError("distance comparison changed an archived baseline score")
    return dict(scores=count, max_delta=delta)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--volatility", action="store_true", help="fit path-only volatility on the same ATLAS R1 windows")
    args = parser.parse_args()
    paths = {name: args.out.with_suffix(ext) for name, ext in (("config", ".config.json"),
        ("fit", ".fit.json"), ("raw", ".raw.json.gz"), ("summary", ".summary.json"), ("failure", ".failure.json"))}
    if args.volatility:
        paths["replay"] = args.out.with_suffix(".replay.json")
    if any(path.exists() for path in paths.values()):
        raise FileExistsError(args.out)
    training, ff, target, width, horizon, stride, parents = load_protocol()
    local = tomllib.loads((coverage.ROOT / "configs/local.toml").read_text())
    atlas_root = Path(local["paths"]["atlas"])
    training, overlap = screen_training(training, atlas_root, ff["runs"], local["groups"])
    names = ("scripts/v2_benchmark_fastfolding_transfer.py", "scripts/v2_fastfolding_linked_distance.py",
             "scripts/v2_benchmark_atlas_controls.py", "scripts/v2_benchmark_atlas_contact_memory.py",
             "prism/v2/atlas.py", "prism/v2/benchmark_scores.py", "prism/v2/dynamics.py", "prism/v2/multistep_memory.py",
             "prism/v2/streaming_memory.py", "prism/v2/fastfolding_audit.py", "prism/memory.py", "prism/data.py")
    if args.volatility:
        names += ("prism/v2/volatility_memory.py", "prism/v2/state_dependent_noise.py", "prism/v2/rollout_training.py")
        old_config, old_summary, old_raw = (TRANSFER_CHECKPOINT.with_suffix(suffix) for suffix in
                                           (".config.json", ".summary.json", ".raw.json.gz"))
        files = (old_config, old_summary, old_raw)
        hashes = {p: coverage._digest(p) for p in files}
        reference = json.loads(old_summary.read_bytes())
        previous = json.loads(old_config.read_bytes())
        if (reference["config_sha256"] != hashes[old_config] or reference["raw_sha256"] != hashes[old_raw]
                or reference["failures"] or training != previous["training"]
                or previous["prefixes"] != target["prefix"] or previous["evaluator"] != target["truth"]):
            raise ValueError("the original ATLAS transfer comparison has changed")
        with gzip.open(old_raw, "rt") as stream:
            old_rows = json.load(stream)
        parents.update({str(p.relative_to(coverage.ROOT)): h for p, h in hashes.items()})
    config = dict(schema="prism-fastfolding-atlas-distance-transfer-v1", parents=parents,
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_sha256={name: coverage._digest(coverage.ROOT / name) for name in names},
        role="ATLAS R1 training, source-shift FastFolding development only", training=training,
        static_sequence_screen=overlap, prefixes=target["prefix"], evaluator=target["truth"],
        metric=ff["metric_for_future_models"], stride_ns=stride, observed_frames=width, forecast_frames=horizon,
        target_fractions=ff["target_pair_fractions"], training_hop=controls.FIT_HOP, ridge=controls.RIDGE,
        half_life_ns=HALF_LIFE_NS, refine_leads=LEADS, refine_maxiter=70, seeds=controls.SEEDS,
        samples_per_seed=controls.ROLLOUT_SAMPLES, state_scalars=dict(persistence=1,var1=1,var11=11,stream2=2,stream2_refined=2))
    if args.volatility:
        config["schema"] = "prism-fastfolding-atlas-volatility-transfer-v1"
        config["volatility"] = dict(warm_start="stream2 fitted one step only", training_seeds=VOLATILITY_SEEDS,
            pairs=VOLATILITY_PAIRS, maxiter=VOLATILITY_ITERATIONS, objective="paired log-distance CRPS at the frozen leads",
            persistent_scalars=dict(refit_constant=2, prefix_volatility=3, rolling_volatility=3))
    coverage._write(paths["config"], config)
    digest = coverage._digest(paths["config"])
    print(paths["config"], digest, "ATLAS training sources", len(training), flush=True)
    timings = defaultdict(float)
    started = perf_counter()
    try:
        models, diagnostics, origins = fit_models(training, atlas_root, config["target_fractions"], width, horizon, stride,
                                                 timings, volatility=args.volatility)
        rows = evaluate(target, ff, models, width, horizon, timings)
        summary = summarize(rows)
        coverage._write(paths["fit"], dict(config_sha256=digest, training_origins=origins,
            per_target=[{name: archive_state(model) for name, model in arms.items()} for arms in models],
            refinements=diagnostics))
        if args.volatility:
            parity = verify_scores(rows, old_rows)
            saved = json.loads(paths["fit"].read_bytes())
            restored = [{name: restore_state(state) for name, state in arms.items()} for arms in saved["per_target"]]
            replay_timing = defaultdict(float)
            rechecked = evaluate(target, ff, restored, width, horizon, replay_timing)
            coverage._write(paths["replay"], dict(config_sha256=digest, fit_sha256=coverage._digest(paths["fit"]),
                failures=[], previous_transfer=parity, restored=verify_scores(rechecked, rows), timings_s=dict(replay_timing)))
            summary["replay_sha256"] = coverage._digest(paths["replay"])
        with paths["raw"].open("xb") as stream:
            with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as writer:
                writer.write(json.dumps(rows, allow_nan=False, separators=(",", ":")).encode())
        coverage._write(paths["summary"], dict(config_sha256=digest, fit_sha256=coverage._digest(paths["fit"]),
            raw_sha256=coverage._digest(paths["raw"]), windows=len({row["case_id"] for row in rows}),
            task_instances=len(rows), failures=[], elapsed_s=perf_counter() - started, timings_s=dict(timings), **summary))
    except Exception:
        coverage._write(paths["failure"], dict(config_sha256=digest, error=traceback.format_exc(),
                                             elapsed_s=perf_counter() - started, timings_s=dict(timings)))
        raise
    print(paths["summary"], summary)


if __name__ == "__main__":
    main()
