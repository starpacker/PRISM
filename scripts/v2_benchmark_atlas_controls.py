"""Score ATLAS T02/T04 controls on the frozen, development-only v2 cohort."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib

import numpy as np

from prism import data
from prism.v2 import atlas, dynamics
from prism.v2.benchmark_scores import score_paths
from prism.v2.labels import label_future
from prism.v2.operators import execute
from prism.v2.taskspec import parse_task
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_benchmark_task_coverage_v2 as extension


FROZEN_CONFIG = coverage.DEST / "task_coverage_atlas_t02_t04_v2_config.json"
FROZEN_RAW = coverage.DEST / "task_coverage_atlas_t02_t04_v2_raw.json"
FROZEN_CONFIG_HASH = "b4f4df9e085c23384f1406dc7136c234b9c16ccae546408b8f5dfaee7722c410"
FROZEN_RAW_HASH = "067c2f74ab5bd58f7d41403cb0bec83befb3f5f442abf48466af60e82c38399c"
TRACKS = {"train", "validation_replica", "validation_protein"}
SEEDS = (20261128, 20261129, 20261130)
BOOTSTRAP_SEED = 20261202
ROLLOUT_SAMPLES = 32
FIT_HOP = 5
RIDGE = 1e-4


def train_climatology(rows):
    counts = defaultdict(lambda: [0, 0])
    for row in rows:
        if row["track"] != "train":
            continue
        for query in row["queries"]:
            if query["family"] != "T04":
                continue
            for window in query["risk_windows"]:
                counts[query["kind"]][0] += window["event_lead"] is not None
                counts[query["kind"]][1] += 1
    if set(counts) != {"formation", "break"}:
        raise ValueError("train climatology needs eligible origins in both event directions")
    return {kind: dict(rate=events / total, events=events, eligible=total)
            for kind, (events, total) in counts.items()}


def encode(family, values):
    if family == "T02":
        return np.stack((np.sin(values), np.cos(values)), axis=-1)
    if family not in {"T04", "T11"} or np.any(values <= 0) or not np.isfinite(values).all():
        raise ValueError("length observables must be finite and positive")
    return np.log(values)[..., None]


def decode(family, values):
    if family == "T02":
        if not np.isfinite(values).all() or np.any(np.all(values == 0, axis=-1)):
            raise ValueError("invalid circular rollout vector")
        return np.arctan2(values[..., 0], values[..., 1])
    with np.errstate(over="ignore", under="ignore"):
        distances = np.exp(values[..., 0])
    if family not in {"T04", "T11"} or not np.isfinite(distances).all() or np.any(distances <= 0):
        raise ValueError("invalid rollout length observable")
    return distances


def _case_key(row):
    return tuple(row[field] for field in extension.KEY_FIELDS)


def _window_key(row):
    return (*_case_key(row), row["query"], row["origin"])


def baseline_rows(archive, climatology):
    rows = []
    for case in archive:
        if case["track"] == "train":
            continue
        identity = {field: case[field] for field in extension.KEY_FIELDS}
        for query in case["queries"]:
            fields = dict(identity, family=query["family"], kind=query["kind"], query=query["task_id"])
            if query["family"] == "T02":
                for origin, score in zip(query["eligible_starts"], query["persistence_circular_energy"], strict=True):
                    rows.append(dict(fields, origin=origin, scores=dict(persistence=score)))
            else:
                rate = climatology[query["kind"]]["rate"]
                for window in query["risk_windows"]:
                    event = window["event_lead"] is not None
                    rows.append(dict(fields, origin=window["start"], event_lead=window["event_lead"],
                        scores=dict(no_transition=float(event), train_climatology=(rate - event) ** 2)))
    return rows


def summarize(rows):
    """Equal weights for proteins and canonical groups after window and seed averaging."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["track"], row["family"]].append(row)
        groups[row["track"], f'{row["family"]}_{row["kind"]}'].append(row)
    result = {}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for (track, family), group in sorted(groups.items()):
        methods = set(group[0]["scores"])
        if any(set(row["scores"]) != methods for row in group):
            raise ValueError(f"unpaired control denominator for {track} {family}")
        by_protein = defaultdict(list)
        membership = {}
        for row in group:
            by_protein[row["system"]].append(row)
            if membership.setdefault(row["system"], row["cluster"]) != row["cluster"]:
                raise ValueError("inconsistent canonical membership")
        per_cluster = defaultdict(list)
        for protein, cluster in membership.items():
            per_cluster[cluster].append(protein)
        sorted_clusters = sorted(per_cluster)
        reference_method = "persistence" if family.startswith("T02") else "train_climatology"
        scores = {}
        for method in sorted(methods):
            protein_scores = {protein: float(np.mean([r["scores"][method] for r in protein_rows]))
                              for protein, protein_rows in sorted(by_protein.items())}
            cluster_scores = [float(np.mean([protein_scores[protein] for protein in per_cluster[cluster]]))
                              for cluster in sorted_clusters]
            scores[method] = dict(macro_score=float(np.mean(cluster_scores)), per_protein=protein_scores,
                                  eligible_windows=len(group), clusters=len(sorted_clusters),
                                  event_count=sum(r.get("event_lead") is not None for r in group),
                                  cluster_scores=cluster_scores)
        if "target_history_var" in scores:
            deltas = np.array(scores["target_history_var"]["cluster_scores"]) - scores[reference_method]["cluster_scores"]
            draws = rng.integers(len(deltas), size=(5000, len(deltas)))
            scores["target_history_var"]["minus_reference"] = dict(
                arm=reference_method, mean=float(deltas.mean()),
                ci95=np.quantile(deltas[draws].mean(axis=1), [0.025, 0.975]).tolist())
        result.setdefault(track, {})[family] = scores
    return result


def load_projected(atlas_root, case):
    pdb = atlas_root / case["pdb"]
    if coverage._digest(pdb) != case["pdb_sha256"] or coverage._tag(atlas_root / case["xtc"]) != case["xtc_stat"]:
        raise ValueError("source fingerprint changed after the task freeze")
    replica = data.inspect_atlas(pdb, case["replica"])
    if sha256(replica.sequence.encode()).hexdigest() != case["seq_hash"]:
        raise ValueError("source sequence changed after the task freeze")
    stride = round(coverage.STRIDE_NS / replica.dt_ns)
    if stride < 1 or not np.isclose(stride * replica.dt_ns, coverage.STRIDE_NS, rtol=0, atol=1e-8):
        raise ValueError("source grid does not match the frozen task stride")
    structure = atlas.build_structure(replica, np.arange(0, replica.n_frames, stride))
    if coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("source fingerprint changed during projection")
    values = {}
    for query in case["queries"]:
        task = parse_task(query["task"])
        trace = execute(task.observable, structure)
        if not np.isfinite(trace).all():
            raise ValueError(f"{task.id} has a non-finite projection")
        values[task.id] = trace
    return values


def _model_group(query):
    return query["kind"] if query["family"] == "T02" else "distance"


def fit_models(atlas_root, training, timings):
    arrays = defaultdict(list)
    for case in training:
        if case["track"] != "train":
            raise ValueError("VAR fitting may only use training cases")
        tick = perf_counter()
        traces = load_projected(atlas_root, case)
        timings["train_projection"] += perf_counter() - tick
        tick = perf_counter()
        for query in case["queries"]:
            if query["kind"] == "break":
                continue  # formation and break share the same contact distance
            task = parse_task(query["task"])
            values = encode(query["family"], traces[task.id])
            x, y = dynamics.make_windows(values, task.protocol.history_frames)
            arrays[_model_group(query)].append((x[::FIT_HOP].copy(), y[::FIT_HOP].copy()))
        timings["training_windows"] += perf_counter() - tick
    tick = perf_counter()
    models, counts = {}, {}
    for name, blocks in arrays.items():
        x, y = (np.concatenate([block[index] for block in blocks]) for index in (0, 1))
        models[name] = dynamics.TokenDynamics.fit(x, y, ridge=RIDGE)
        counts[name] = len(x)
    timings["fit"] += perf_counter() - tick
    return models, counts


def _case_scores(atlas_root, case, by_query, models, timings):
    tick = perf_counter()
    traces = load_projected(atlas_root, case)
    timings["evaluation_projection"] += perf_counter() - tick
    scores = {}
    for query in case["queries"]:
        task = parse_task(query["task"])
        family = query["family"]
        values = traces[task.id]
        eligibility = by_query.get(task.id, [])
        if family == "T04":
            registered = [(row["origin"], row["event_lead"]) for row in eligibility]
            starts = coverage.window_origins(len(values), task.protocol.history_frames, task.horizon_frames)
            verified = coverage.contact_windows(values, starts, task)
            if [(row["start"], row["event_lead"]) for row in verified] != registered:
                raise ValueError(f"{task.id} eligibility or event differs from the archived truth")
        model = models[_model_group(query)]
        for row in eligibility:
            origin = row["origin"]
            key = _window_key(row)
            prefix = values[origin - task.protocol.history_frames + 1:origin + 1].copy()
            initial = encode(family, prefix)
            label = label_future(task, values, origin)
            if family == "T02":
                persistence = coverage.circular_energy(np.full((1, task.horizon_frames), prefix[-1]), label.values)
                if not np.isclose(persistence, row["scores"]["persistence"], rtol=1e-12, atol=1e-12):
                    raise ValueError(f"{task.id} persistence differs from the archived truth")
            tick = perf_counter()
            identity_seed = int.from_bytes(sha256(json.dumps(key).encode()).digest()[:4], byteorder="little")
            scores_per_seed = []
            for seed in SEEDS:
                stream = np.random.SeedSequence([seed, identity_seed])
                paths = dynamics.generate(model, initial, task.horizon_frames, ROLLOUT_SAMPLES, stream)
                paths = decode(family, paths)
                if family == "T02":
                    score = coverage.circular_energy(paths, label.values)
                else:
                    score = score_paths(task, paths, label)
                scores_per_seed.append(score)
            timings["generate_decode_score"] += perf_counter() - tick
            scores[key] = scores_per_seed
    return scores


def _model_artifact(models, counts):
    return {name: dict(history=model.history, mean=model.mean.tolist(), scale=model.scale.tolist(),
                       coef=model.coef.tolist(), noise=model.noise.tolist(), training_windows=counts[name])
            for name, model in models.items()}


def config_for_run(source_hashes, code_commit):
    return dict(schema="prism-benchmark-atlas-controls-v1", cohort_sha256=FROZEN_CONFIG_HASH,
        label_archive_sha256=FROZEN_RAW_HASH, source_sha256=source_hashes, code_commit=code_commit,
        scope="ATLAS development controls, no test cases",
        matched_origins="same frozen task instances, risk sets and eligible origin windows for all arms",
        simple_controls=dict(T02="persistence on the unit-circle embedding",
                             T04="no-transition and per-direction event climatology using only train R1"),
        target_history_var=dict(T02="train-only one-step VAR in sin/cos for phi and psi separately; "
            "free rollout then atan2 readout",
            T04="train-only one-step VAR on log centroid distance; free rollout then exp readout",
            ridge=RIDGE, fit_window_step=FIT_HOP, rollout_samples=ROLLOUT_SAMPLES, seeds=SEEDS,
            W_ns=coverage.HISTORY_NS, stride_ns=coverage.STRIDE_NS, prediction_ns=coverage.HORIZON_NS,
            history_frames=round(coverage.HISTORY_NS / coverage.STRIDE_NS) + 1,
            fitted_state_scalars={"T02": 42, "T04": 21}),
        metric={"T02": "mean circular energy score", "T04": "hard event Brier score"},
        aggregation="window/seed mean per protein, equal protein weights within canonical groups, "
                    "equal group weights within tracks, paired cluster bootstrap",
        bootstrap_seed=BOOTSTRAP_SEED, bootstrap_samples=5000)


def run(atlas_root, config_hash):
    if coverage._digest(FROZEN_CONFIG) != FROZEN_CONFIG_HASH or coverage._digest(FROZEN_RAW) != FROZEN_RAW_HASH:
        raise ValueError("the frozen task cohort or raw event archive changed")
    cohort, archived = (json.loads(p.read_bytes()) for p in (FROZEN_CONFIG, FROZEN_RAW))
    if (archived["protocol_sha256"] != FROZEN_CONFIG_HASH or archived["failures"]
            or {row["track"] for row in archived["rows"]} != TRACKS):
        raise ValueError("invalid or incomplete ATLAS development archive")
    if len(cohort["cases"]) != len(archived["rows"]):
        raise ValueError("incomplete archive")
    for case, row in zip(cohort["cases"], archived["rows"], strict=True):
        extension.validate_reused_row(case, row)

    timings = defaultdict(float)
    tick = perf_counter()
    climatology = train_climatology(archived["rows"])
    rows = baseline_rows(archived["rows"], climatology)
    output = dict(config_sha256=config_hash, climatology=climatology, failures=[],
                  simple_controls=summarize(rows))
    timings["simple_controls"] = perf_counter() - tick
    training = [case for case in cohort["cases"] if case["track"] == "train"]
    try:
        models, counts = fit_models(atlas_root, training, timings)
    except (OSError, ValueError, RuntimeError) as exc:
        output.update(rows=rows, timings_s=dict(timings))
        output["failures"].append(dict(stage="fit", detail=str(exc)))
        return output
    output["models"] = _model_artifact(models, counts)
    by_case = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_case[_case_key(row)][row["query"]].append(row)
    for case in cohort["cases"]:
        if case["track"] == "train":
            continue
        try:
            scores = _case_scores(atlas_root, case, by_case[_case_key(case)], models, timings)
            for query_rows in by_case[_case_key(case)].values():
                for row in query_rows:
                    per_seed = scores[_window_key(row)]
                    row["target_history_var_seeds"] = per_seed
                    row["scores"]["target_history_var"] = float(np.mean(per_seed))
        except (OSError, ValueError, RuntimeError) as exc:
            output["failures"].append(dict(system=case["system"], track=case["track"], detail=str(exc)))
    if not output["failures"]:
        output["summary"] = summarize(rows)
    output.update(rows=rows, timings_s=dict(timings))
    return output


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=coverage.DEST)
    options = parser.parse_args()
    root = coverage.ROOT
    atlas_root = Path(tomllib.loads((root / "configs/local.toml").read_text())["paths"]["atlas"])
    source_files = (
        Path(__file__).resolve(), root / "prism/data.py",
        *(root / f"prism/v2/{name}.py" for name in ("atlas", "benchmark_scores", "dynamics", "labels",
                                                  "operators", "taskspec")),
        *(root / p for p in ("scripts/v2_benchmark_task_coverage.py", "scripts/v2_benchmark_task_coverage_v2.py")),
    )
    sources = {str(path.relative_to(root)): coverage._digest(path) for path in source_files}
    config = options.output / "atlas_controls_t02_t04_v1_config.json"
    artifact = options.output / "atlas_controls_t02_t04_v1_raw.json"
    if artifact.exists():
        raise FileExistsError(artifact)
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    coverage._write(config, config_for_run(sources, revision))
    print(config, coverage._digest(config), flush=True)
    tick = perf_counter()
    output = run(atlas_root, coverage._digest(config))
    output["elapsed_s"] = perf_counter() - tick
    coverage._write(artifact, output)
    print(artifact, coverage._digest(artifact), flush=True)
    for track, groups in output.get("summary", output["simple_controls"]).items():
        print(track, {group: {name: round(v["macro_score"], 6) for name, v in arms.items()}
                      for group, arms in groups.items()})
    if output["failures"]:
        raise SystemExit("ATLAS control comparison contains recorded failures")


if __name__ == "__main__":
    main()
