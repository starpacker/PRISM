"""Reissue the frozen ATLAS T02 labels and VAR controls with physical dihedrals."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import tomllib
import traceback

import mdtraj as md
import numpy as np

from prism import data
from prism.v2 import atlas, dynamics
from prism.v2.labels import label_future
from prism.v2.operators import execute
from prism.v2.taskspec import parse_task
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_benchmark_atlas_context_sampling import load_checkpoint
from scripts.v2_benchmark_atlas_r3_scores import load_registry
from prism.v2.query_projector import project_query

TOLERANCE_RAD = 3e-6
ROLES = {"train": 30, "validation_protein": 51, "validation_replica": 30, "validation_replica_3": 30}


def circular_discrepancy(a, b):
    delta = np.asarray(a)-np.asarray(b)
    return float(np.max(np.abs(np.arctan2(np.sin(delta), np.cos(delta)))))


def registry(args):
    cohort, archive, _, parents = trial.load_inputs()
    _, _, _, _, checkpoint = load_checkpoint(args.selector)
    r3, r3raw, r3hash = load_registry(args.r3_registry, checkpoint)
    common_config, common_raw = (args.common.with_suffix(f".{k}.json") for k in ("config", "coverage"))
    config, common = (json.loads(p.read_bytes()) for p in (common_config, common_raw))
    if (config["schema"] != "prism-atlas-matched-task-protocol-v1" or common["failures"]
            or common["config_sha256"] != coverage._digest(common_config)
            or any(coverage._digest(coverage.ROOT/k) != v for k, v in config["parents"].items())
            or any(config["parents"].get(k) != v for k, v in (parents | r3hash | checkpoint).items())
            or any(coverage._digest(coverage.ROOT/k) != v for k, v in r3["historical_split_sha256"].items())):
        raise ValueError("the frozen three-task membership or its sources changed")
    cases = list(zip(cohort["cases"]+r3["cases"], archive["rows"]+r3raw["rows"], strict=True))
    if Counter(c["track"] for c, _ in cases) != ROLES:
        raise ValueError("full source cohort changed")
    matched = {}
    for registered, row in zip(config["cases"], common["rows"], strict=True):
        if controls._case_key(registered) != controls._case_key(row["record"]):
            raise ValueError("mixed identities in common registration")
        matched[controls._case_key(row["record"])] = {(w["tasks"]["T02"], w["origin"]) for w in row["risk"] if w["tasks"]}
    hashes = parents | r3hash | {str(p): coverage._digest(p) for p in (common_config, common_raw)}
    return cases, matched, hashes, {role: row["common_origins"] for role, row in common["coverage"].items()}


def ordered_indices(task, structure):
    if task.observable.op != "torsion" or len(task.observable.args) != 4:
        raise ValueError("T02 requires a signed four-point torsion")
    ids = []
    for atom in task.observable.args:
        if atom.op != "center":
            raise ValueError("expected one addressed atom at each torsion vertex")
        hits = np.flatnonzero(atom.args[0].mask(structure))
        if len(hits) != 1:
            raise ValueError("ambiguous torsion vertex")
        ids.append(int(hits[0]))
    return ids


def native_trace(args):
    root, case, archived = args
    tick = time.perf_counter()
    identity = {k: case[k] for k in trial.extension.KEY_FIELDS}
    reference, native = trial.load_case_geometry(root, case, archived)
    queries = []
    for spec, legacy in zip(case["queries"], archived["queries"], strict=True):
        if spec["family"] != "T02":
            continue
        task = parse_task(spec["task"])
        ids = ordered_indices(task, reference)
        if ids != spec["atom_indices"] or task.id != legacy["task_id"]:
            raise ValueError("registered ordered atoms or query identity changed")
        bound = project_query(task, reference)
        values = execute(task.observable, native)
        independent = md.compute_dihedrals(md.Trajectory(native.xyz_nm[:, ids], None), [[0, 1, 2, 3]],
                                           periodic=False)[:, 0]
        delta = circular_discrepancy(values, independent)
        if not np.isfinite(delta) or delta > TOLERANCE_RAD:
            raise ValueError(f"physical angle differs from direct MDTraj dihedral by {delta} rad for {identity}/{task.id}")
        starts = list(coverage.window_origins(len(values), task.protocol.history_frames, task.horizon_frames))
        if starts != legacy["eligible_starts"] or list(bound.atom_indices) != sorted(ids):
            raise ValueError("the corrected observable changed frozen origin or support")
        queries.append(dict(family="T02", kind=spec["kind"], task=spec["task"], query=task.id,
                      task_sha256=task.hash, binding_sha256=bound.binding_hash, ordered_atoms=ids, starts=starts,
                      discrepancy_rad=delta, trace_rad=values, legacy_persistence=legacy["persistence_circular_energy"]))
    if Counter(q["kind"] for q in queries) != {"phi": 2, "psi": 2}:
        raise ValueError("incomplete phi/psi manifest")
    return dict(identity=identity, sampled_frames=archived["sampled_frames"], queries=queries), time.perf_counter()-tick


def fit_var(training):
    blocks = defaultdict(list)
    for case in training:
        if case["identity"]["track"] != "train" or case["identity"]["replica"] != 1:
            raise ValueError("VAR fits use frozen R1 only")
        for q in case["queries"]:
            task = parse_task(q["task"])
            x, y = dynamics.make_windows(controls.encode("T02", q["trace_rad"]), task.protocol.history_frames)
            blocks[q["kind"]].append((x[::controls.FIT_HOP], y[::controls.FIT_HOP]))
    fitted, counts = {}, {}
    for kind, chunks in blocks.items():
        x, y = (np.concatenate(parts) for parts in zip(*chunks, strict=True))
        fitted[kind] = dynamics.TokenDynamics.fit(x, y, ridge=controls.RIDGE)
        counts[kind] = len(x)
    return fitted, counts


def rollout(task, identifiers, observed, model, seed, *, noise_dimensions):
    if observed.shape != (len(identifiers), task.protocol.history_frames) or noise_dimensions not in (2, 3):
        raise ValueError("the generator requires exactly the legal history and registered noise dimensions")
    noise = trial.forecast_innovations(trial.forecast_seed_keys(identifiers), seed, task.horizon_frames,
                                       noise_dimensions, 1)[..., :2]
    return controls.decode("T02", dynamics.generate_batch(model, controls.encode("T02", observed), noise))


def seeded_scores(task, forecasts, labels):
    return np.stack([trial.score_ensembles(task, "T02", paths[:, None], labels)[:, 0] for paths in forecasts], axis=-1)


def score_case(inputs):
    case, common, models = inputs
    started = time.perf_counter()
    identity = case["identity"]
    rows, seen = [], set()
    for q in case["queries"]:
        task = parse_task(q["task"])
        ids = [dict(identity, family="T02", kind=q["kind"], query=task.id, origin=s) for s in q["starts"]]
        starts = np.asarray(q["starts"])
        observed = q["trace_rad"][starts[:,None]+np.arange(1-task.protocol.history_frames, 1)]
        keys = [controls._window_key(row) for row in ids]
        keep = np.array([(task.id, row["origin"]) in common for row in ids])
        unseen = identity["track"] != "train"
        if unseen:
            paths = [rollout(task, keys, observed, models[q["kind"]], seed, noise_dimensions=2) for seed in controls.SEEDS]
            selected = [key for include, key in zip(keep, keys, strict=True) if include]
            common_paths = ([rollout(task, selected, observed[keep], models[q["kind"]], seed, noise_dimensions=3)
                            for seed in controls.SEEDS] if selected else [])
        labels = [label_future(task, q["trace_rad"], row["origin"]) for row in ids]
        persistence = [coverage.circular_energy(np.full((1,task.horizon_frames), last), label.values)
                       for last, label in zip(observed[:, -1], labels, strict=True)]
        if unseen:
            scores = seeded_scores(task, paths, labels)
            joined = iter(seeded_scores(task, common_paths, [label for label, k in zip(labels, keep, strict=True) if k])
                          if common_paths else ())
        for i, row in enumerate(ids):
            row.update(matched=bool(keep[i]), scores=dict(persistence=persistence[i]),
                       old_persistence=q["legacy_persistence"][i])
            if unseen:
                row["var_seeded"] = scores[i].tolist()
                row["scores"]["target_history_var"] = float(scores[i].mean())
                if keep[i]:
                    common_score = next(joined)
                    row["common_var_seeded"] = common_score.tolist()
            if keep[i]:
                seen.add((task.id, row["origin"]))
            rows.append(row)
    if seen != common:
        raise ValueError("physical registry omitted paired three-task origins")
    return rows, time.perf_counter()-started


def replay_one(root, case, row, query, model):
    """Read 21 native frames, generate, then open the following 50 frames only for scoring."""
    spec = next(q for q in case["queries"] if q["task"]["id"] == row["query"])
    task = parse_task(spec["task"])
    origin = row["origin"]
    width, steps = task.protocol.history_frames, task.horizon_frames
    pdb = root / case["pdb"]
    replica = data.inspect_atlas(pdb, case["replica"])
    if (coverage._digest(pdb) != case["pdb_sha256"] or coverage._tag(replica.path) != case["xtc_stat"]
            or sha256(replica.sequence.encode()).hexdigest() != case["seq_hash"]):
        raise ValueError("native replay source changed")
    stride = round(task.protocol.stride_ns/replica.dt_ns)
    prefix = atlas.build_structure(replica, np.arange(origin-width+1, origin+1)*stride)
    if ordered_indices(task, prefix) != query["ordered_atoms"] or project_query(task, prefix).binding_hash != query["binding_sha256"]:
        raise ValueError("native replay changed atom binding")
    observed = execute(task.observable, prefix)
    key = controls._window_key(row)
    seeds = trial.forecast_seed_keys([key])
    direct = [controls.decode("T02", dynamics.generate(model, controls.encode("T02", observed), steps,
              controls.ROLLOUT_SAMPLES, np.random.SeedSequence([seed,seeds[0]]))) for seed in controls.SEEDS]
    common = ([rollout(task, [key], observed[None], model, seed, noise_dimensions=3)[0] for seed in controls.SEEDS]
              if row["matched"] else [])
    future = atlas.build_structure(replica, np.arange(origin+1,origin+steps+1)*stride)
    if coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("native replay source changed during generation")
    truth = execute(task.observable, future)
    delta = circular_discrepancy(truth, np.asarray(query["trace_rad"])[origin+1:origin+steps+1])
    values = [coverage.circular_energy(np.full((1, steps), observed[-1]), truth),
              *(coverage.circular_energy(p, truth) for p in direct+common)]
    expected = [row["scores"]["persistence"], *row["var_seeded"], *row.get("common_var_seeded",())]
    max_score = float(np.max(np.abs(np.asarray(values)-expected)))
    if max(delta, max_score) > 1e-12:
        raise ValueError("native future label or restored VAR differs from the batch")
    return dict(identity=key, kind=row["kind"], native_history_frames=width, native_future_frames=steps,
                max_label_delta_rad=delta, max_score_delta=max_score, seeded_scores=values)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("selector", "r3-registry", "common", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    paths = {k:args.out.with_suffix(f".{s}") for k, s in (("config","config.json"),("fit","fit.json"),("raw","raw.json.gz"),
             ("replay","replay.json"),("summary","summary.json"),("failure","failure.json"))}
    if any(p.exists() for p in paths.values()):
        raise FileExistsError(args.out)
    cases, matched, parents, expected = registry(args)
    code = ("scripts/v2_benchmark_atlas_t02_physical.py","scripts/v2_benchmark_atlas_controls.py",
            "scripts/v2_benchmark_atlas_context.py","scripts/v2_benchmark_task_coverage.py","prism/data.py",
            "prism/v2/atlas.py","prism/v2/taskspec.py","prism/v2/labels.py","prism/v2/operators.py",
            "prism/v2/query_projector.py","prism/v2/dynamics.py")
    config = dict(schema="prism-atlas-t02-physical-v2", parents=parents, code_commit=subprocess.check_output(
        ["git","rev-parse","HEAD"],text=True).strip(), code_sha256={n:coverage._digest(coverage.ROOT/n) for n in code},
        native_roles=ROLES, common_expected=expected, workers=args.workers, tolerance_rad=TOLERANCE_RAD,
        independent_reference=dict(library="mdtraj",version=md.__version__, method="compute_dihedrals periodic=False, ordered original PDB atoms"),
        design="preserve task, metric, ordered atoms, splits and all eligible origins; replace numerical dihedral values",
        rollout=dict(seeds=controls.SEEDS, samples=controls.ROLLOUT_SAMPLES, history_ns=2, forecast_ns=5, stride_ns=.1,
                     full="original target VAR consumes 2-dimensional draws", matched="joint VAR consumes first 2 of 3-dimensional draws"),
        fit=dict(source="30 training R1 only",parameter_groups=["phi","psi"],hop=controls.FIT_HOP,ridge=controls.RIDGE),
        bootstrap=dict(unit="canonical cluster", draws=5000, seed=controls.BOOTSTRAP_SEED))
    coverage._write(paths["config"], config)
    digest = coverage._digest(paths["config"])
    print(paths["config"], digest, flush=True)
    root = Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
    start = time.perf_counter()
    durations = defaultdict(float)
    try:
        native = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for training in (True, False):
                inputs = ((root, c, a) for c, a in cases if (c["track"] == "train") == training)
                role = "training" if training else "development"
                for record, dt in pool.map(native_trace, inputs):
                    native.append(record)
                    durations[role+"_projection_worker_s"] += dt
                if training:
                    tick = time.perf_counter()
                    models, counts = fit_var(native)
                    durations["fit_s"] = time.perf_counter()-tick
                    coverage._write(paths["fit"], dict(config_sha256=digest,models=controls._model_artifact(models, counts),
                        training_sources=[r["identity"] for r in native]))
                    print("R1 VAR fitted",counts, flush=True)
            rows = []
            for result, dt in pool.map(score_case,((c,matched.get(controls._case_key(c["identity"]),set()),models) for c in native)):
                rows.extend(result)
                durations["score_worker_s"] += dt
        if Counter(r["track"] for r in rows if r["matched"]) != expected or len(set(controls._window_key(r) for r in rows))!=len(rows):
            raise ValueError("missing or duplicate frozen task windows")
        tracks = {name:dict(cases=sum(c["identity"]["track"] == name for c in native),
                tasks=sum(len(c["queries"]) for c in native if c["identity"]["track"] == name),
                windows=sum(r["track"] == name for r in rows), matched=expected[name],
                legacy_persistence_changed=sum(r["track"] == name and abs(r["scores"]["persistence"]-r["old_persistence"])>1e-12 for r in rows))
                for name in ROLES}
        eval_rows = [r for r in rows if r["track"] != "train"]
        common_rows = [dict(r,scores=dict(persistence=r["scores"]["persistence"],target_history_var=float(np.mean(r["common_var_seeded"]))))
                     for r in eval_rows if r["matched"]]
        by_case = {controls._case_key(c):c for c, _ in cases}
        by_query = {(controls._case_key(c["identity"]),q["query"]):q for c in native for q in c["queries"]}
        restored = json.loads(paths["fit"].read_bytes())["models"]
        models = {kind: dynamics.TokenDynamics(v["history"],*(np.asarray(v[k]) for k in ("mean","scale","coef","noise")),controls.RIDGE)
                for kind, v in restored.items()}
        checks = []
        for role in sorted(ROLES.keys()-{"train"}):
            for kind in ("phi","psi"):
                for common in (False,True):
                    row = next(r for r in eval_rows if r["track"] == role and r["kind"] == kind and r["matched"]  == common)
                    key = controls._case_key(row)
                    checks.append(replay_one(root,by_case[key],row,by_query[key,row["query"]],models[kind]))
        fit_hash = coverage._digest(paths["fit"])
        coverage._write(paths["replay"],dict(config_sha256=digest, fit_sha256=fit_hash, results=checks, failures=[]))
        max_rad = max(q["discrepancy_rad"] for c in native for q in c["queries"])
        n_angles = sum(len(q["trace_rad"]) for c in native for q in c["queries"])
        for c in native:
            for q in c["queries"]:
                q["trace_rad"] = q["trace_rad"].tolist()
        with paths["raw"].open("xb") as stream, gzip.GzipFile(fileobj=stream,mode="wb",mtime=0) as packed:
            packed.write(json.dumps(dict(traces=native,rows=rows),separators=(",",":"),allow_nan=False).encode())
        coverage._write(paths["summary"],dict(config_sha256=digest, fit_sha256=fit_hash, raw_sha256=coverage._digest(paths["raw"]),
            replay_sha256=coverage._digest(paths["replay"]),failures=[],mdtraj_max_error_rad=max_rad,verified_angles=n_angles,
            coverage=tracks,full_scores=controls.summarize(eval_rows),matched_scores=controls.summarize(common_rows),
            training_persistence=controls.summarize([r for r in rows if r["track"] == "train"]), timings_s=dict(durations),
            elapsed_s=time.perf_counter() - start))
    except Exception:
        coverage._write(paths["failure"],dict(config_sha256=digest,elapsed_s=time.perf_counter() - start,error=traceback.format_exc(),
                                              timings_s=dict(durations)))
        raise
    print(paths["summary"], len(rows), "registered windows", flush=True)


if __name__ == "__main__":
    main()
