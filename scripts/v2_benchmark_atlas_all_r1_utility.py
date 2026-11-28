"""Compare frozen matched-window and all-eligible-window R1 utility training."""

from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import tomllib
import traceback

import numpy as np

from scripts import v2_audit_atlas_physical_torsion as audit
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_multitask as joint
from scripts import v2_benchmark_atlas_multitask_rolling as rolling
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_refit_atlas_physical_torsion import BASE, CORRECTION, OPERATOR, STEMS

PARENT = BASE / "atlas_multitask_foldwise_t11_v1"
TORSION = BASE / "atlas_t02_physical_v2"
ARMS = ("matched", "all")


def registered_windows(cases, protocol):
    windows, matched = {}, set()
    for case, local, reg in cases:
        if case["track"] != "train":
            continue
        if case["replica"] != 1:
            raise ValueError("full utility training requires R1")
        prefix = controls._case_key(case)
        for q in local["queries"]:
            starts = q["eligible_starts"] if q["family"] == "T02" else [w["start"] for w in q["risk_windows"]]
            for origin in starts:
                key = (*prefix, q["task_id"], origin)
                if key in windows:
                    raise ValueError("duplicate registered training key")
                windows[key] = q["family"]
        global_task = joint.task_for(protocol, 0, reg["n_ca"], 300)
        for w in reg["risk"]:
            key = (*prefix, global_task.id, w["origin"])
            if key in windows:
                raise ValueError("duplicate T11 training window")
            windows[key] = "T11"
            if w["tasks"]:
                matched.update((*prefix, task, w["origin"]) for task in w["tasks"].values())
    if not matched <= windows.keys():
        raise ValueError("matched task schedule is not nested in the declared full eligibility set")
    return windows, matched


def population(keys, windows):
    rows = sorted((key, windows[key]) for key in keys)
    return dict(identity_sha256=sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest(),
                windows=dict(Counter(family for _, family in rows)),
                clusters={f:len({k[1] for k, family in rows if family == f}) for f in joint.FAMILIES})


def estimate_case(args):
    source, fold, dynamic_state = args
    shared, projection_s = joint.project_case(source)
    case = shared.projected
    protocol = source[3]
    models = {tuple(n.split(":")):rolling.restore_route(s, controls.RIDGE) for n,s in dynamic_state.items()}
    records, timings = [], defaultdict(float)
    timings["projection_s"] = projection_s
    compact_case = trial.Case(case.metadata, None, ())
    for q in case.queries:
        if not q.starts:
            continue
        target, values, static, full = joint.projection_inputs(case, q)
        seeds, blocks = joint.seeds_and_blocks(q.family, protocol, training=True)
        identities, bank = trial.measure(case, q, models, target, values, timings, seeds=seeds, sample_blocks=blocks,
                                         operator_conditioned=True)
        compact_query = replace(q, bound=None, target=None, context=None, maps=())
        records.append((compact_case, compact_query, identities, static, full, bank))
    return fold, records, dict(timings)


def scope_record(record, mask, gain):
    case, q, identities, static, full, _ = record
    selected = [row for row, flag in zip(identities, mask, strict=True) if flag]
    return case, q, selected, static[mask], full[mask], gain[mask]


def fit_rankers(records):
    rankers, _, scales = trial.fit_utility(records, equal_family=True)
    for family in joint.FAMILIES:
        singles = [item for item in records if item[1].family == family]
        rankers[family] = trial.fit_utility(singles, equal_family=True)[0]["learned"]
    return rankers, scales


def crossfit(root, cases, protocol, folds, fit, parent_training, all_windows, matched, workers):
    prior = audit.indexed_banks(dict(training=parent_training), True)
    if set(prior) != matched:
        raise ValueError("registered matched keys differ from the corrected parent")
    records = {arm:[] for arm in ARMS}
    raw, seen, times = [], set(), Counter()
    max_delta = 0.

    def inputs():
        for case, local, registry in cases:
            if case["track"] != "train":
                continue
            fold = folds[case["cluster"]]
            state = fit["folds"][str(fold)]
            held = {c for c,f in folds.items() if f == fold}
            if set(state["training_clusters"]) != set(folds)-held or set(state["held_clusters"]) != held:
                raise ValueError("the held R1 cluster contributed to its dynamics fit")
            yield (root, case, local, protocol, registry), fold, state["dynamics"]

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for fold, group, costs in pool.map(estimate_case, inputs()):
            times.update(costs)
            for rec in group:
                case, q, ids, static, full, bank = rec
                names = [c.name for c in q.candidates]
                membership = []
                for i,row in enumerate(ids):
                    key = controls._window_key(row)
                    if key in seen or all_windows.get(key) != q.family:
                        raise ValueError("duplicate or unregistered full R1 utility window")
                    seen.add(key)
                    in_small = key in matched
                    membership.append(in_small)
                    if in_small:
                        family, old_fold, old_names, original = prior.pop(key)
                        if (family, old_fold, old_names) != (q.family, fold, names):
                            raise ValueError("changed source fold or physical bank")
                        max_delta = max(max_delta, float(np.max(np.abs(bank[i]-original))))
                avg = bank.mean(axis=-1)
                gain = avg[:, :1] - avg[:, 1:]
                records["all"].append((case,q,ids,static,full,gain))
                if any(membership):
                    records["matched"].append(scope_record(rec, np.asarray(membership), gain))
                raw.append(dict(fold=fold, identities=ids, in_matched=membership, candidates=names,
                                candidate_scores_seeded=bank.tolist()))
    if seen != all_windows.keys() or prior or max_delta > 1e-12:
        raise ValueError(f"R1 bank or membership changed; matched max score discrepancy {max_delta}")
    tick = time.perf_counter()
    fitted = {arm:fit_rankers(records[arm]) for arm in ARMS}
    times["fit_rankers_s"] = time.perf_counter()-tick
    return {a:x[0] for a,x in fitted.items()}, {a:x[1] for a,x in fitted.items()}, raw, dict(times), max_delta


def evaluate(shared, rankers, previous_by_case):
    key = controls._case_key(shared.projected.metadata)
    rows = {a:[] for a in ARMS}
    picked = {a:joint.predict_choices(shared, rankers[a]) for a in ARMS}
    for old in previous_by_case[key]:
        family = old["family"]
        bank = np.asarray(old["candidate_scores"])
        for arm in ARMS:
            current = joint.selection_for(family, picked[arm][old["origin"]], shared.fixed)
            scores = {k:bank[index+1].tolist() for k,index in current.items()}
            scores["target_history_var"] = old["seeded"]["target_history_var"]
            values = {k:float(np.mean(v)) for k,v in scores.items()}
            for control in ("persistence","train_climatology","rolling_memory","hgb_ema_rms3","direct_hgb","legacy_var21"):
                if control in old["scores"]:
                    values[control] = old["scores"][control]
            policy = "from_"+family
            if old["scores"]["target_stream"] != values["target_stream"]:
                raise ValueError("fixed pure target score changed during selector comparison")
            values["original_rank"] = old["scores"][policy]
            values["original_stop"] = old["scores"]["learned_stop"]
            ident = {k:old[k] for k in (*joint.KEYS, "origin", "family", "query", "kind", "trials")}
            if "event_lead" in old:
                ident["event_lead"] = old["event_lead"]
            rows[arm].append(dict(ident, choices=current, parent_rank=old["choices"][policy],
                parent_stop=old["choices"]["learned_stop"], scores=values, seeded=scores))
    return rows


def paired_differences(raw, summaries):
    rng = np.random.default_rng(controls.BOOTSTRAP_SEED)
    out = {}
    for role in sorted(summaries["all"]["scores"]):
        for family in joint.FAMILIES:
            scores = {a:summaries[a]["scores"][role][family] for a in ARMS}
            primary = "from_"+family
            group = out.setdefault(role, {}).setdefault(family, {})
            n = scores["all"][primary]["clusters"]
            draws = rng.integers(n, size=(5000,n))

            def pair(a, policy, b, control):
                x = np.asarray(scores[a][policy]["cluster_scores"])
                y = np.asarray(scores[b][control]["cluster_scores"])
                diff = x-y
                return dict(mean=float(diff.mean()), ci95=np.quantile(diff[draws].mean(axis=1), [.025,.975]).tolist())

            group["paired"] = {}
            for a in ARMS:
                for policy in (primary,"learned_stop"):
                    for other in ("target_stream","original_rank","original_stop","learned_stop","fixed_aux",
                                  *(f"from_{k}" for k in joint.FAMILIES if k!=family)):
                        if policy != other:
                            group["paired"][f"{a}/{policy}-{a}/{other}"] = pair(a,policy,a,other)
            for policy in (primary,"learned_stop"):
                group["paired"][f"all/{policy}-matched/{policy}"] = pair("all",policy,"matched",policy)
            windows = {a:[r for r in raw[a] if (r["track"],r["family"]) == (role,family)] for a in ARMS}
            if [controls._window_key(r) for r in windows["all"]] != [controls._window_key(r) for r in windows["matched"]]:
                raise ValueError("unequal development denominators in parameter-free rerouting")
            group["windows"] = len(windows["all"])
            group["selected_aux"] = {a:sum(r["choices"]["learned_stop"]>=0 for r in rs) for a,rs in windows.items()}
            group["selected_aux"]["original"] = sum(r["parent_stop"]>=0 for r in windows["all"])
            group["forced_rank_changed"] = sum(a["choices"][primary]!=b["choices"][primary]
                for a,b in zip(windows["all"],windows["matched"],strict=True))
            group["matched_original_rank_changes"] = sum(r["choices"][primary]!=r["parent_rank"] for r in windows["matched"])
            group["matched_original_stop_changes"] = sum(r["choices"]["learned_stop"]!=r["parent_stop"] for r in windows["matched"])
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1,9), default=4)
    args = parser.parse_args()
    paths = {k:args.out.with_suffix(s) for k,s in (("config",".config.json"),("fit",".fit.json"),("raw",".raw.json.gz"),
             ("summary",".summary.json"),("replay",".replay.json"),("failure",".failure.json"))}
    if any(p.exists() for p in paths.values()):
        raise FileExistsError(args.out)
    original, parent_summary = audit.checked_run(PARENT)
    fit = json.loads(PARENT.with_suffix(".fit.json").read_bytes())
    parent = json.loads(PARENT.with_suffix(".config.json").read_bytes())
    physical = json.loads(TORSION.with_suffix(".summary.json").read_bytes())
    frozen = sha256(subprocess.check_output(["git","show",f"{CORRECTION}:{OPERATOR}"])).hexdigest()
    if (parent["source_sha256"][OPERATOR] != frozen or physical["failures"] or physical["mdtraj_max_error_rad"]>3e-6
            or any(coverage._digest(coverage.ROOT/p)!=h for p,h in parent["sources"].items())):
        raise ValueError("the source fit requires the corrected physical T02 and foldwise T11 donors")
    cases, protocol, folds, registry, _, _ = joint.load_inputs(Namespace(**{k:BASE/n for k,n in STEMS.items()}))
    all_windows, matched = registered_windows(cases, protocol)
    roots = {arm:population(scope,all_windows) for arm,scope in (("matched",matched),("all",all_windows.keys()))}
    if parent["training_cluster_folds"]!=folds or any(roots["matched"]["windows"][f]!=registry["train"]["common_origins"]
                                                      for f in joint.FAMILIES):
        raise ValueError("source folds or training opportunity counts changed")
    deps = [PARENT.with_suffix(ext) for ext in (".config.json",".fit.json",".summary.json",".raw.json.gz",".replay.json")]
    deps.extend(TORSION.with_suffix(ext) for ext in (".config.json",".summary.json",".raw.json.gz"))
    files = [Path(__file__).resolve(), *(coverage.ROOT/p for p in ("scripts/v2_benchmark_atlas_context.py",
        "scripts/v2_benchmark_atlas_multitask.py","scripts/v2_benchmark_atlas_multitask_rolling.py",OPERATOR,"prism/v2/context_projector.py"))]
    coverage._write(paths["config"],dict(schema="prism-atlas-all-eligible-r1-utility-v1",
        code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        code_sha256={str(p):coverage._digest(p) for p in files}, parents={str(p):coverage._digest(p) for p in deps},
        semantic_lineage=dict(torsion_fixed_commit=CORRECTION, physical_operator_sha256=frozen,
                              active_operator_sha256=coverage._digest(coverage.ROOT/OPERATOR)),
        training_cohorts=roots, strict_nesting=True, training_cluster_folds=folds,
        representation="same shared physical candidate bank, corrected T02, rolling-A T04, per-fold stable onset-A T11",
        weighting="uniform families; uniform represented clusters within each family; uniform eligible windows in each "
                  "cluster/family cell; uniform candidates within each window. Weighted R1-only family gain normalization.",
        outcome="all minus matched forced selection and allowed STOP, each versus pure target, frozen rank and original STOP",
        sampling=dict(train_paths_per_seed=joint.TRAIN_BLOCKS*trial.SAMPLES, deploy=parent["rollout"]),
        workers=args.workers, aggregation="paired 5000 canonical-cluster bootstrap, pointwise 95%, separate development tracks"))
    cfg = coverage._digest(paths["config"])
    print(paths["config"],roots,flush=True)
    start = time.perf_counter()
    timings = {}
    root = Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
    try:
        rankers, scales, training, costs, max_delta = crossfit(root,cases,protocol,folds,fit,original["training"],
                                                            all_windows,matched,args.workers)
        timings["train_worker"] = costs
        coverage._write(paths["fit"],dict(config_sha256=cfg, rankers={a:trial.ranker_artifact(v) for a,v in rankers.items()},
            utility_scales=scales, parent_fit_sha256=parent_summary["fit_sha256"], folds_reference=str(PARENT.with_suffix(".fit.json"))))
        previous_by_case, templates = defaultdict(list), {controls._case_key(x["record"]):x for x in original["layouts"]}
        for row in original["rows"]:
            previous_by_case[controls._case_key(row)].append(row)
        result = {a:[] for a in ARMS}
        layouts = {}
        wall = time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            inputs = ((root,c,local,protocol,reg) for c,local,reg in cases if c["track"]!="train")
            for shared, duration in pool.map(joint.project_case, inputs):
                key = controls._case_key(shared.projected.metadata)
                layout = layouts[key] = joint.case_layout(shared)
                if json.loads(json.dumps(layout))!=templates.pop(key):
                    raise ValueError("evaluation candidate inventory changed")
                scored = evaluate(shared,rankers,previous_by_case)
                for arm in ARMS:
                    result[arm].extend(scored[arm])
        if templates:
            raise ValueError("unscored evaluation cases")
        timings["development_native_projection_and_rerouting_wall_s"] = time.perf_counter()-wall
        summaries = {a:joint.summarize(rows,layouts,registry) for a,rows in result.items()}
        comparisons = paired_differences(result,summaries)
        saved = json.loads(paths["fit"].read_bytes())
        replays = {a:joint.replay(root,cases,result[a],layouts,dict(fit,rankers=saved["rankers"][a]),protocol,
                                       model_loader=rolling.restore_route) for a in ARMS}
        fit_hash = coverage._digest(paths["fit"])
        coverage._write(paths["replay"],dict(config_sha256=cfg,fit_sha256=fit_hash,failures=[],results=replays))
        with paths["raw"].open("xb") as stream, gzip.GzipFile(fileobj=stream,mode="wb",mtime=0) as packed:
            packed.write(json.dumps(dict(training=training,rows=result),separators=(",",":"),allow_nan=False).encode())
        coverage._write(paths["summary"],dict(config_sha256=cfg,fit_sha256=fit_hash,raw_sha256=coverage._digest(paths["raw"]),
            replay_sha256=coverage._digest(paths["replay"]), failures=[], matched_fold_seed_max_delta=max_delta,
            elapsed_s=time.perf_counter()-start, timings_s=timings, comparisons=comparisons, arms=summaries))
    except Exception:
        coverage._write(paths["failure"],dict(config_sha256=cfg,elapsed_s=time.perf_counter()-start,error=traceback.format_exc(),
                                             timings_s=timings))
        raise
    print(paths["summary"],sum(len(r["identities"]) for r in training),"full R1 task windows",flush=True)


if __name__ == "__main__":
    main()
