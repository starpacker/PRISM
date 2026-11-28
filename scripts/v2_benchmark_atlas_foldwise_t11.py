"""Cross-fit stable T11 onset dynamics together with corrected T02 and rolling T04."""

from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib
import traceback

import numpy as np

from prism.v2.dynamics import TokenDynamics
from prism.v2.passage_training import refine_passage_model
from scripts import v2_audit_atlas_physical_torsion as audit
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_multitask as joint
from scripts import v2_benchmark_atlas_multitask_rolling as rolling
from scripts import v2_benchmark_atlas_t11_coupling as coupling
from scripts import v2_benchmark_atlas_t11_memory as scalar
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_refit_atlas_physical_torsion import BASE, STEMS


PARENT = BASE/"atlas_multitask_physical_torsion_rolling_v2"
PURE = BASE/"atlas_t11_onset_memory_v1"
COUPLED = BASE/"atlas_t11_physical_torsion_coupling_v2"
SEED = 20261218
TARGET = ("gyration", "target")


def load_run(prefix):
    raw, summary = audit.checked_run(prefix)
    fit = json.loads(prefix.with_suffix(".fit.json").read_bytes())
    return raw, fit, summary


def registered_training(shared):
    q = shared.projected.queries[-1]
    source = shared.projected.metadata
    if q.family != "T11" or source["track"] != "train" or source["replica"] != 1:
        raise ValueError("the onset donor requires training R1 gyration")
    origins = np.asarray([w["origin"] for w in shared.windows], dtype=int)
    rows = [dict({k:source[k] for k in joint.KEYS}, family=q.family, kind=q.kind, query=q.task.id,
                 origin=w["origin"], event_lead=w["event_lead"]) for w in shared.windows]
    values = controls.encode("T11", q.target/q.encoding_scale)
    width = q.task.protocol.history_frames
    histories = values[origins[:,None] + np.arange(1-width, 1)]
    future = values[origins[:,None] + np.arange(1, q.task.horizon_frames+1)]
    # Independent check in physical threshold coordinates before using the training event.
    if np.any(histories[:, -1, 0] > 0):
        raise ValueError("registered R1 window already exceeded its fixed radius")
    hits = (future[:, :-1, 0] > 0) & (future[:, 1:, 0] > 0)
    observed = np.where(hits.any(axis=1), np.argmax(hits, axis=1) + 2, q.task.horizon_frames+1)
    if not np.array_equal(observed, scalar.observed_event(rows)):
        raise ValueError("training donor dwell/onset differs from original registration")
    return rows, histories, future


def training_subset(packed, allowed):
    selected = [(rows,x,y) for cluster, (rows,x,y) in packed.items() if cluster in allowed]
    rows = [row for group, _, _ in selected for row in group]
    if len({controls._window_key(r) for r in rows}) != len(rows) or any(
            r["cluster"] not in allowed or r["track"] != "train" or r["replica"] != 1 for r in rows):
        raise ValueError("duplicate or held-out source in donor estimation")
    x = np.concatenate([x for _,x,_ in selected])
    y = np.concatenate([y for _,_,y in selected])
    return rows, x, y


def corrected_routes(parent_states, rows, history, future):
    start = perf_counter()
    base = {tuple(k.split(":")):rolling.restore_route(v, controls.RIDGE)
            for k,v in parent_states.items() if k.startswith("gyration:")}
    positive = sum(r["event_lead"] is not None for r in rows)
    fallback = None
    trace = {}
    if 0 < positive < len(rows):
        refined, trace = refine_passage_model(base[TARGET], history, future, scalar.observed_event(rows),
            np.ones(len(rows)), log_threshold=0., path_leads=scalar.PATH_LEADS, event_leads=scalar.DEADLINES,
            event_lead_weights=np.ones(len(scalar.DEADLINES)), temperature=.01, event_weight=1.,
            pairs=32, seed=SEED, maxiter=60)
        if not trace["accepted"]:
            fallback = "training objective did not improve under stable scalar dynamics"
    else:
        refined = base[TARGET]
        fallback = "no event or no censored example in the training complement"
    if fallback:
        routes = base
        radii = {":".join(k):coupling.spectral_radius(v) for k,v in routes.items()}
        if max(radii.values()) > coupling.CAP:
            raise ValueError("zero-correction fallback exceeds the registered cap")
        attempts = [dict(fraction=0., radii=radii, unstable={})]
    else:
        routes, attempts = coupling.stable_routes(base, refined)
        if attempts[-1]["fraction"] == 0.:
            fallback = "all positive correction fractions violated the training-matrix stability rule"
    counts = {":".join(k):parent_states[":".join(k)]["training_windows"] for k in base}
    states = trial.dynamics_artifact(routes, counts, {})
    training_only = dict(rows=rows, risk_windows=len(rows), event_windows=positive,
        risk_clusters=len({r["cluster"] for r in rows}), positive_clusters=len({r["cluster"] for r in rows if r["event_lead"] is not None}),
        observed_sha256=sha256(history.tobytes()).hexdigest(), future_sha256=sha256(future.tobytes()).hexdigest(),
        scalar_fit=trace, scalar_model=trial.dynamics_artifact({TARGET:refined}, {"gyration:target":len(rows)}, {})["gyration:target"],
        stability=attempts, fraction=attempts[-1]["fraction"], fallback=fallback, seconds=perf_counter()-start)
    return parent_states | states, training_only


def crossfit(projected, packed, folds, parent_fit, parent_training, protocol, timings):
    old = audit.indexed_banks(dict(training=parent_training), True)
    records, raw, states = [], [], {}
    for fold in sorted(set(folds.values())):
        name = str(fold)
        held = sorted(c for c,f in folds.items() if f == fold)
        complement = sorted(set(folds)-set(held))
        parent = parent_fit["folds"][name]
        if held != parent["held_clusters"] or complement != parent["fit_clusters"] or set(packed) != set(folds):
            raise ValueError("T11 and corrected T04/T02 donors have different training cohorts")
        subset = training_subset(packed, complement)
        bound, donor = corrected_routes(parent["dynamics"], *subset)
        states[name] = dict(held_clusters=held, training_clusters=complement, donor=donor, dynamics=bound)
        timings["fit_donor_s"] += donor["seconds"]
        models = {tuple(k.split(":")):rolling.restore_route(v, controls.RIDGE) for k,v in bound.items()}
        for shared in projected:
            case = shared.projected
            if case.metadata["cluster"] not in held:
                continue
            for q in joint.batches(shared):
                target, values, static, full = joint.projection_inputs(case, q)
                seeds, blocks = joint.seeds_and_blocks(q.family, protocol, training=True)
                identities, bank = trial.measure(case, q, models, target, values, timings, seeds=seeds,
                                                sample_blocks=blocks, operator_conditioned=True)
                names = [c.name for c in shared.bank]
                for r, values_for_window in zip(identities, bank, strict=True):
                    family, previous_fold, candidates, original = old.pop(controls._window_key(r))
                    if (family, previous_fold, candidates) != (q.family, fold, names):
                        raise ValueError("held source or candidate inventory changed")
                    if q.family != "T11" and not np.array_equal(values_for_window, original):
                        raise ValueError("the unchanged physical target or contact route changed score")
                means = bank.mean(axis=-1)
                records.append((case,q,identities,static,full,means[:,:1]-means[:,1:]))
                raw.append(dict(fold=fold, candidates=names, identities=identities, candidate_scores_seeded=bank.tolist()))
        print("fold", fold, "complement", len(complement), "risk", len(subset[0]), "events", donor["event_windows"],
              "fraction", donor["fraction"], "fallback", donor["fallback"], flush=True)
    if old:
        raise ValueError("not all registered held-fold task utilities were recovered")
    t = perf_counter()
    rankers, _, scales = trial.fit_utility(records)
    specialists = {family:trial.fit_utility([r for r in records if r[1].family == family])[0]["learned"]
                   for family in joint.FAMILIES}
    timings["fit_utility_s"] += perf_counter()-t
    return rankers | specialists, scales, states, raw


def augment_frozen(rows, parent, stable):
    for row in rows:
        key = controls._window_key(row)
        old = parent.pop(key)
        family = row["family"]
        bank = np.asarray(row["candidate_scores"])
        expected = stable.pop(key) if family == "T11" else old
        if (row["trials"] != old["trials"] or row.get("event_lead") != old.get("event_lead")
                or not np.array_equal(bank, expected["candidate_scores"])):
            raise ValueError("freshly fitted deployment route changed frozen candidate scores")
        for arm in ("persistence","target_history_var"):
            if row["scores"][arm] != old["scores"][arm]:
                raise ValueError("raw-baseline controls changed under the new ranker")
        own = f"from_{family}"
        index = old["choices"][own]
        row["parent_choice"] = index
        row["frozen_choices"] = old["choices"]
        row["scores"]["frozen_rank_same_dynamics"] = float(bank[index+1].mean())
        row["scores"]["frozen_stop_same_dynamics"] = float(bank[old["choices"]["learned_stop"]+1].mean())
        row["scores"]["warm_rank"] = old["scores"][own]
    return rows


def paired_stop(summary):
    out = {}
    rng = np.random.default_rng(controls.BOOTSTRAP_SEED)
    for role, families in summary["scores"].items():
        for family in joint.FAMILIES:
            arms = families[family]
            n = arms["target_stream"]["clusters"]
            draws = rng.integers(n, size=(5000,n))
            for method in (f"from_{family}", "learned_stop"):
                for other in ("target_stream", "learned_stop", "frozen_rank_same_dynamics", "frozen_stop_same_dynamics",
                              *(f"from_{f}" for f in joint.FAMILIES if f != family)):
                    if method == other:
                        continue
                    delta = np.asarray(arms[method]["cluster_scores"]) - arms[other]["cluster_scores"]
                    out.setdefault(role, {}).setdefault(family, {})[method+"-"+other] = dict(mean=float(delta.mean()),
                        ci95=np.quantile(delta[draws].mean(axis=1), [.025,.975]).tolist())
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    paths = {k:args.out.with_suffix(ext) for k,ext in (("config",".config.json"), ("raw",".raw.json.gz"),
        ("fit",".fit.json"), ("summary",".summary.json"), ("replay",".replay.json"), ("failure",".failure.json"))}
    if any(p.exists() for p in paths.values()):
        raise FileExistsError(args.out)
    source, parent_fit, parent_summary = load_run(PARENT)
    stable_rows, stable_fit, stable_summary = load_run(COUPLED)
    _, pure_fit, _ = load_run(PURE)
    cases, protocol, folds, registry, _, earlier = joint.load_inputs(Namespace(**{n:BASE/s for n,s in STEMS.items()}))
    parent_cfg = json.loads(PARENT.with_suffix(".config.json").read_bytes())
    if parent_cfg["training_cluster_folds"] != folds or not stable_summary["variants"].get("onset_a"):
        raise ValueError("different folds or missing full A-donor comparator")
    deps = [p.with_suffix(ext) for p in (PARENT, PURE, COUPLED) for ext in (".summary.json", ".fit.json", ".raw.json.gz")]
    deps.extend((PARENT.with_suffix(".lineage.json"), BASE/"atlas_multitask_physical_torsion_v2.audit.json"))
    files = (Path(__file__), *(Path(name) for name in parent_cfg["code_sha256"]), Path("prism/v2/operators.py"),
             Path("scripts/v2_benchmark_atlas_t11_memory.py"), Path("scripts/v2_benchmark_atlas_t11_coupling.py"))
    coverage._write(paths["config"],dict(schema="prism-atlas-foldwise-stable-t11-v1", seed=SEED, 
        training_cluster_folds=folds, sources={str(p):coverage._digest(p) for p in deps},
        source_sha256={str(p):coverage._digest(p) for p in files}, code_commit=subprocess.check_output(
        ["git","rev-parse","HEAD"], text=True).strip(), dataset="original R1 matched fixed-Rg risk origins, five held-cluster folds",
        horizon=protocol["horizon_frames"], physical_grid=parent_cfg["grid"], metrics=parent_cfg["metrics"],
        rollout=parent_cfg["rollout"], training_paths_per_seed=joint.TRAIN_BLOCKS*trial.SAMPLES,
        training=dict(paths=scalar.PATH_LEADS, deadlines=scalar.DEADLINES, equal_deadline_weights=True,
                      pairs=32, maxiter=60, temperature_log_ratio=.01, event_weight=1.),
        matrix_selection=dict(fractions=coupling.FRACTIONS, maximum_radius=coupling.CAP),
        fallback="zero correction if an outcome class is absent, the stable training objective fails to improve or only zero passes the cap; fail closed on bad data or an unsafe warm kernel",
        primary="T11 intended vs STOP (target-only), swapped T02/T04 and frozen parent-ranker choices on exactly the same new dynamics",
        statistics="same original 5000 cluster bootstrap, pointwise 95%; development tracks separate", workers=args.workers))
    cfg = coverage._digest(paths["config"])
    root = Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
    started, timings, dev = perf_counter(), defaultdict(float), defaultdict(float)
    def sources(training):
        return ((root,c,local,protocol,reg) for c,local,reg in cases if (c["track"] == "train") == training)

    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            projected = []
            for shared, elapsed in pool.map(joint.project_case,sources(True)):
                projected.append(shared)
                timings["native_worker_s"] += elapsed
        packed = {s.projected.metadata["cluster"]:registered_training(s) for s in projected}
        rankers, scales, fold_states, training = crossfit(projected, packed, folds, parent_fit, source["training"], protocol, timings)
        risk, hist, future = training_subset(packed, set(folds))
        if risk != pure_fit["training_rows"]:
            raise ValueError("full R1 donor training windows differ from the original scalar fit")
        bound, final = corrected_routes(parent_fit["models"], risk, hist, future)
        timings["fit_donor_s"] += final["seconds"]
        if (final["scalar_model"] != pure_fit["models"]["gyration:onset_a"] or any(
                v != stable_fit["variants"]["onset_a"]["models"][k] for k,v in bound.items() if k.startswith("gyration:"))):
            raise ValueError("fresh full R1 donor or stable coupled route differs from the independent A checkpoint")
        archived = dict(config_sha256=cfg, models=bound, var=parent_fit["var"], folds=fold_states, final_donor=final,
            rankers=trial.ranker_artifact(rankers), utility_scales=scales, climatology=parent_fit["climatology"])
        coverage._write(paths["fit"], archived)
        models = {tuple(k.split(":")):rolling.restore_route(v,controls.RIDGE) for k,v in bound.items()}
        var = {k:TokenDynamics(v["history"], *(np.asarray(v[n]) for n in ("mean","scale","coef","noise")),ridge=v["ridge"])
               for k,v in archived["var"].items()}
        climate = {k:np.asarray(v) for k,v in archived["climatology"].items()}
        parent = {controls._window_key(r):r for r in source["rows"]}
        stable = {controls._window_key(r):r for r in stable_rows["onset_a"]}
        parent_layouts = {controls._case_key(r["record"]):r for r in source["layouts"]}
        layouts, rows = {}, []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for shared, elapsed in pool.map(joint.project_case,sources(False)):
                dev["native_worker_s"] += elapsed
                key = controls._case_key(shared.projected.metadata)
                layout = layouts[key] = joint.case_layout(shared)
                if json.loads(json.dumps(layout)) != parent_layouts.pop(key):
                    raise ValueError("development program, atom or support changed")
                group = joint.evaluate_case(shared, models, var, rankers, climate, protocol, earlier, dev)
                rows.extend(augment_frozen(group, parent, stable))
        if parent or stable or parent_layouts:
            raise ValueError("unscored records in reference archives")
        summary = joint.summarize(rows, layouts, registry)
        replay = joint.replay(root,cases,rows,layouts,json.loads(paths["fit"].read_bytes()),protocol,model_loader=rolling.restore_route)
        fit_sha = coverage._digest(paths["fit"])
        coverage._write(paths["replay"],dict(config_sha256=cfg,fit_sha256=fit_sha,failures=[],results=replay))
        with paths["raw"].open("xb") as f, gzip.GzipFile(fileobj=f,mode="wb",mtime=0) as z:
            z.write(json.dumps(dict(layouts=list(layouts.values()),rows=rows,training=training),allow_nan=False,separators=(",",":")).encode())
        coverage._write(paths["summary"],dict(config_sha256=cfg, fit_sha256=fit_sha, replay_sha256=coverage._digest(paths["replay"]),
            raw_sha256=coverage._digest(paths["raw"]), failures=[], elapsed_s=perf_counter()-started,
            timings_s=dict(training=dict(timings),development=dict(dev)),
            frozen_comparison=rolling.comparisons(rows, summary), stop_comparison=paired_stop(summary), **summary))
        print(len(rows),"development task windows; full donor fraction",final["fraction"],flush=True)
    except Exception:
        coverage._write(paths["failure"],dict(config_sha256=cfg,elapsed_s=perf_counter()-started,
                                               timings_s=dict(training=dict(timings),development=dict(dev)),error=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
