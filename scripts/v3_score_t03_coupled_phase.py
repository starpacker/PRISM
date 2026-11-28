"""Fit and audit joint phase dynamics on frozen T03 auxiliary layouts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import traceback

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from prism.v2 import atlas
from prism.v2.operators import execute
from prism.v2.relational_dynamics import chart, wrap
from prism.v3 import angular_phase as phase
from prism.v3 import coupled_phase as joint
from prism.v3 import t03_critics as scoring
from scripts import v3_atlas_conditional_auxiliary as prior
from scripts import v3_score_t03_angular_phase as phase_run
from scripts import v3_score_t03_critics as native
from scripts.v2_benchmark_atlas_second_add import read_gzip
from scripts.v2_train_open_relational_projector import writez

DEST = prior.DEST.with_name("atlas_v3_t03_coupled_phase_v1")
CONFIG = DEST / "config.json"
FIT = DEST / "fit.json"
PRED = DEST / "forecasts.json.gz"
SEAL = DEST / "seal.json"
RAW = DEST / "scores.json.gz"
SUMMARY = DEST / "summary.json"
LAYOUTS = prior.DEST / "forecast.json.gz"
ANGLE_ALONE = phase_run.FORECASTS
ARMS = ("target3", "target4", "attention", "attention_blocked", "pooled", "blind", "finite_search", "swapped_region")
CASE_FIELDS = ("system", "cluster", "track", "replica")
DIGEST = prior.base.file_hash


def freeze():
    registered_prior, roster = prior.registered()
    parent_phase = phase_run.registered()[0]
    files = (Path(__file__), Path(joint.__file__), Path(phase.__file__), Path(phase_run.__file__),
             Path(prior.__file__), prior.CONFIG, prior.DEST / "fit.json", prior.DEST / "dynamics.json", LAYOUTS,
             phase_run.CONFIG, phase_run.FIT, phase_run.MODEL, ANGLE_ALONE, phase_run.SEAL)
    r1 = [case["cluster"] for case in roster["train"]]
    if sorted(parent_phase["r1_clusters"]) != sorted(r1) or len(r1) != 120:
        raise ValueError("phase and conditional R1 rosters differ")
    prior.coverage._write(CONFIG, dict(
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        snapshots={str(p.resolve().relative_to(Path.cwd())): DIGEST(p) for p in files},
        outcome_sha256=registered_prior["labels_sha256"], train_clusters=r1,
        dev_cases=111, dev_windows=2961, arms=ARMS, history_frames=21, horizon_frames=50, stride_ns=.1,
        seeds=registered_prior["seeds"], draws=32, fit_hop=5, train_selection_seed=20261220,
        material_brier=.01, bootstrap_seed=20261203, bootstrap_draws=5000,
        dynamics="Frozen angular phase checkpoint supplies activity prior, H3 core probabilities and emissions. Refit R1 H3, H4 and H3+H1 logit residuals against that common base. Typed AR(1) chart increments for auxiliary use current target H3. Both consume the old generated state before they update together.",
        ablation="Attention blocked sets peer logit features to zero and withdraws centered target messages from auxiliary, with the same weights, layout, static inputs and innovations. Swapped region takes the previous frozen same-operator selection. No peer updates use truth or future positions.",
        fit="R1 two native torsion sites. Fit from disjoint registered 50-step physical blocks at every fifth transition. Select legal pairs from first 21 R1 frames: previous attention and finite plus one deterministic random candidate per legal operator. Fit target and auxiliary dynamics without event labels. The one persistent activity bit is shared by all models.",
        score="Only sealed dev prefixes/static geometry while forecasting; score 49-lead T03 Brier after Git-sealed forecast/weights. Keep R2, R3, and unseen R1 apart. Also report core changes, observed/terminal calibration, physical feedback, and exact archive controls. No confirmation or test.",
    ))


def registered():
    cfg = prior.base.read(CONFIG)
    if any(DIGEST(Path(p)) != fingerprint for p, fingerprint in cfg["snapshots"].items()):
        raise ValueError("coupled phase dependencies changed")
    return cfg, prior.registered()[1]


def train_case(argument):
    case, cfg, threshold = argument
    tick = perf_counter()
    if (case["track"], case["replica"]) != ("train", 1):
        raise ValueError("coupled phase only fits frozen R1 trajectories")
    root = prior.deploy.source_root()
    trajectory, stride = prior.base.kernel.geometry(root, case)
    coordinates = atlas.build_structure(trajectory, np.arange(0, trajectory.n_frames, stride))
    reference = native.static_structure(case)
    tasks = prior.raw_tasks(root, case)
    bank, kinds, values, refs, targets = prior.physical_tables(reference, coordinates, tasks)
    context = prior.static_context(reference, tasks, bank, kinds)
    starts = np.array(list(prior.coverage.window_origins(coordinates.n_frames, cfg["history_frames"],
                                                       cfg["horizon_frames"])))
    steps = np.arange(0, cfg["horizon_frames"], cfg["fit_hop"])
    index = (starts[:, None] + steps).ravel()
    rng = np.random.default_rng(prior.seed_for(case["cluster"], cfg["train_selection_seed"]))
    own, aux, used = [], [], []
    operator = np.asarray(kinds)
    for (_, task), (series, ref), ctx in zip(tasks, targets, context, strict=True):
        _, family, descriptors = phase_run.node_context(task.observable, reference, ref)
        activity = phase.block_labels(series[starts[:, None] + np.arange(cfg["horizon_frames"] + 1)])
        mode = np.repeat(activity > threshold, len(steps))
        history = series[index[:, None] + np.arange(-3, 1)]
        next_target = phase.physical_states(series[index + 1])
        own.append(dict(history=history, static=descriptors, family=family, next_core=next_target, mode=mode))
        allowed = ctx[2]
        feature, _ = prior.features(task, series[:cfg["history_frames"]], values[:, :cfg["history_frames"]],
                                     kinds, refs, ctx)
        chosen = int(np.argmax(np.where(allowed, prior.RANKERS["attention"].predict(feature["attention"]), -np.inf)))
        _, rules = prior.rule_choices(kinds, ctx[1], allowed, prior.CFG["near_nm"])
        selections = {chosen, rules[prior.FINITE["T03"]]}
        for kind in joint.AUXILIARY:
            pool = np.flatnonzero(allowed & (operator == kind))
            if len(pool):
                selections.add(int(rng.choice(pool)))
        for i in sorted(selections):
            aux.append(dict(core=len(own)-1, kind=kinds[i], reference=float(refs[i]),
                            value=values[i, index], following=values[i, index + 1]))
            used.append(dict(target=task.hash, operator=kinds[i], candidate=bank[i].name,
                             support=prior.atom_snapshot(bank[i].node, reference)))
    if prior.coverage._tag(trajectory.path) != case["xtc_stat"]:
        raise ValueError("R1 fit source changed")
    return case["cluster"], own, aux, used, perf_counter() - tick


def train(workers):
    cfg, roster = registered()
    if FIT.exists():
        raise FileExistsError(FIT)
    prior_cfg, _ = prior.registered()
    checkpoint = joblib.load(phase_run.MODEL)
    threshold = prior.base.read(phase_run.FIT)["summaries"]["sidechain"]["threshold"]
    tick = perf_counter()
    jobs = ((case, cfg, threshold) for case in roster["train"])
    with ProcessPoolExecutor(max_workers=workers, initializer=prior.install, initargs=(prior_cfg, True)) as pool:
        sources = list(pool.map(train_case, jobs))
    own = [item for _, target, *_ in sources for item in target]
    history = np.concatenate([row["history"] for row in own])
    modes = np.concatenate([row["mode"] for row in own])
    observed = np.concatenate([row["next_core"] for row in own])
    features = np.concatenate([phase.phase_features(row["history"][:, -3:],
        np.broadcast_to(row["static"], (len(row["mode"]), len(row["static"]))),
        np.full(len(row["mode"]), row["family"]), row["mode"]) for row in own])
    baseline = checkpoint["phase_mixture"].predict_proba(features)
    split = np.split(baseline, np.cumsum([len(row["mode"]) for row in own])[:-1])
    paired, pairs_baseline, pairs_y = [], [], []
    by_kind = defaultdict(list)
    cursor = 0
    for _, targets, auxiliaries, *_ in sources:
        for row in auxiliaries:
            item = targets[row["core"]]
            observed_target = item["history"][:, -3:]
            paired.append(joint.target_design(observed_target, item["mode"], row["kind"], row["value"], row["reference"]))
            pairs_baseline.append(split[cursor + row["core"]])
            pairs_y.append(item["next_core"])
            by_kind[row["kind"]].append((row["value"], row["following"],
                                        np.full(len(observed_target), row["reference"]), observed_target))
        cursor += len(targets)
    target, auxiliary = {}, {}
    started = perf_counter()
    with threadpool_limits(limits=min(workers, 6)):
        for width in (3, 4):
            target[f"h{width}"] = joint.fit_target(joint.target_design(history[:, -width:], modes),
                                                   baseline, observed).tolist()
        target["coupled"] = joint.fit_target(np.concatenate(paired), np.concatenate(pairs_baseline),
                                              np.concatenate(pairs_y)).tolist()
        for kind, rows in by_kind.items():
            auxiliary[kind] = joint.fit_auxiliary(kind, *[np.concatenate(col) for col in zip(*rows, strict=True)])
    if set(auxiliary) != set(joint.AUXILIARY):
        raise ValueError("one or more typed auxiliary operators lacked R1 support")
    prior.coverage._write(FIT, dict(config_sha256=DIGEST(CONFIG), target=target, auxiliary=auxiliary,
        phase_model_sha256=DIGEST(phase_run.MODEL), one_step_target_rows=len(history),
        one_step_pair_rows=sum(map(len, pairs_y)), typed_one_step_rows={
            kind: sum(len(row[0]) for row in parts) for kind, parts in by_kind.items()},
        activity_threshold=threshold, train_cluster_count=len(sources),
        supports={cluster: support for cluster, _, _, support, _ in sources},
        extraction_worker_seconds=sum(row[-1] for row in sources), fit_seconds=perf_counter()-started,
        wall_seconds=perf_counter()-tick))
    print("fit R1 coupled dynamics", len(history), sum(map(len, pairs_y)), perf_counter()-tick, flush=True)


_MODELS = None


def initialize_forecast():
    global _MODELS
    fit = prior.base.read(FIT)
    if (fit["config_sha256"], fit["phase_model_sha256"]) != (DIGEST(CONFIG), DIGEST(phase_run.MODEL)):
        raise ValueError("coupled checkpoint provenance changed")
    _MODELS = joblib.load(phase_run.MODEL), fit


def row_metadata(row):
    return {k: row[k] for k in (*CASE_FIELDS, "origin", "query", "initial_basin")}


def forecast_case(arguments):
    case, saved, tasks, cfg = arguments
    tick = perf_counter()
    reference = native.static_structure(case)
    bank = prior.expanded_bank(reference)
    sites = {q.id: q for q in native.tasks(tasks)}
    site_statics = {name: phase_run.node_context(task.observable, reference, float(execute(task.observable, reference)[0]))
                    for name, task in sites.items()}
    groups = defaultdict(list)
    records = []
    for row in saved:
        physical = row["arms"]
        target_atoms, family, descriptors = site_statics[row["query"]]
        task = sites[row["query"]]
        if prior.atom_snapshot(task.observable, reference) != row["target_atoms"]:
            raise ValueError("frozen target binding changed")
        output = dict(**row_metadata(row), arms={})
        records.append(output)
        baseline = physical["target3"]["physical_history"][0]
        for arm in cfg["arms"]:
            source = "attention" if arm == "attention_blocked" else arm
            info = physical[source]
            history = info["physical_history"]
            if history[0][-3:] != baseline or info["retained_bytes"] != (24 if arm == "target3" else 32):
                raise ValueError("frozen target retention or total bytes differ")
            index = info["candidate"]
            if index is None:
                kind, peer, anchor = None, None, None
            else:
                item = bank[index]
                if list(info["operator"]) != ["torsion", item.node.op] or prior.atom_snapshot(
                        item.node, reference) != info["atom_addresses"][1]:
                    raise ValueError("frozen selected auxiliary differs from its mapping")
                kind, peer, anchor = item.node.op, history[1][0], item.reference_value
            output["arms"][arm] = dict(cdf=[], path_sha256=[], physical=[], selection=source,
                                       operator=info["operator"], mapping_sha256=info["mapping_sha256"],
                                       retained_bytes=info["retained_bytes"], feedback=[], auxiliary_step=[])
            groups[arm, kind].append((output, history[0], descriptors, family, peer, anchor))
    timings = Counter()
    for (arm, kind), examples in groups.items():
        start = perf_counter()
        retained = np.asarray([c[1] for c in examples])
        static = np.asarray([c[2] for c in examples])
        family = np.asarray([c[3] for c in examples])
        peer = None if kind is None else np.asarray([c[4] for c in examples])
        peer_ref = None if kind is None else np.asarray([c[5] for c in examples])
        for seed in cfg["seeds"]:
            shape = cfg["draws"], cfg["horizon_frames"]
            draws, activity, noise = [], [], []
            for row, *_ in examples:
                identity = (row["system"], row["replica"], row["origin"])
                u, p = phase_run.phase_draws(identity, seed, *shape)
                draws.append(u)
                activity.append(p)
                noise.append(np.random.default_rng(prior.seed_for(*identity, seed, "coupled-peer")).standard_normal(shape))
            paths, influences = joint.generate(*_MODELS, retained, static, family, np.asarray(draws),
                np.asarray(activity), auxiliary_kind=kind, auxiliary=peer, auxiliary_reference=peer_ref,
                noise=np.asarray(noise), messages=arm != "attention_blocked")
            for (out, *_), generated, influence in zip(examples, paths, influences, strict=True):
                target = generated[..., 0]
                cell = out["arms"][arm]
                cell["cdf"].append(scoring.forecast_cdf(target, out["initial_basin"]).tolist())
                cell["physical"].append(scoring.path_summary(target))
                cell["path_sha256"].append(sha256(generated.tobytes()).hexdigest())
                cell["feedback"].append(influence.tolist())
                if kind is not None:
                    dy = np.diff(chart(kind, generated[..., 1]), axis=-1)
                    if kind == "torsion":
                        dy = wrap(dy)
                    cell["auxiliary_step"].append(float(np.mean(np.abs(dy))))
        timings[arm] += perf_counter() - start
    return records, timings, perf_counter() - tick


def forecast(workers):
    if PRED.exists() or SEAL.exists():
        raise FileExistsError(PRED)
    cfg, roster = registered()
    sites = {(case["system"], case["replica"]): case["queries"] for case in prior.base.read(prior.SITE_REGISTRY)["cases"]
             if case["track"] != "train"}
    previous = read_gzip(LAYOUTS)
    if previous["fit_sha256"] != DIGEST(prior.DEST / "fit.json"):
        raise ValueError("old layout and checkpoint mismatch")
    groups = defaultdict(list)
    for r in previous["rows"]:
        groups[r["system"], r["replica"]].append(r)
    cases = roster["development"]
    if len(cases) != cfg["dev_cases"]:
        raise ValueError("changed coupled-phase cohort")
    jobs = ((c, groups[c["system"], c["replica"]], sites[c["system"], c["replica"]], cfg) for c in cases)
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_forecast) as pool:
        combined = list(pool.map(forecast_case, jobs))
    rows = [row for group, _, _ in combined for row in group]
    if len(rows) != cfg["dev_windows"] or {prior.key(r) for r in previous["rows"]} != {prior.key(r) for r in rows}:
        raise ValueError("coupled forecasts do not match old layout windows")
    time = sum((part[1] for part in combined), Counter())
    writez(PRED, dict(config_sha256=DIGEST(CONFIG), fit_sha256=DIGEST(FIT), rows=rows,
                        costs=dict(each_arm_worker_s=time, worker_seconds=sum(c[2] for c in combined),
                                   wall_seconds=perf_counter()-start), failures=[]))
    prior.coverage._write(SEAL, dict(config_sha256=DIGEST(CONFIG), fit_sha256=DIGEST(FIT),
                                     forecasts_sha256=DIGEST(PRED), rows=len(rows)))
    print("coupled prediction seal", len(rows), DIGEST(PRED), flush=True)


def check_committed(path):
    actual = subprocess.check_output(["git", "hash-object", str(path)], text=True).strip()
    expected = subprocess.check_output(["git", "rev-parse", f"HEAD:{path}"], text=True).strip()
    return actual == expected


def score_rows():
    if RAW.exists() or SUMMARY.exists():
        raise FileExistsError(RAW)
    cfg, _ = registered()
    if not all(check_committed(p) for p in (CONFIG, FIT, PRED, SEAL)):
        raise ValueError("commit coupled fit, forecasts and seal before independent scoring")
    seal = prior.base.read(SEAL)
    if any(seal[key] != DIGEST(p) for p, key in ((CONFIG, "config_sha256"), (FIT, "fit_sha256"),
                                                (PRED, "forecasts_sha256"))):
        raise ValueError("changed coupled forecast seal")
    forecasts = read_gzip(PRED)
    old = {prior.key(r): r for r in read_gzip(LAYOUTS)["rows"]}
    standalone = {prior.key(r): r for r in read_gzip(ANGLE_ALONE)["rows"]}
    if DIGEST(prior.LABELS) != cfg["outcome_sha256"]:
        raise ValueError("changed independent native labels")
    truth = {prior.key(r): r for r in read_gzip(prior.LABELS)["rows"]}
    if set(old) != set(standalone) or set(old) != set(truth) or set(old) != {prior.key(r) for r in forecasts["rows"]}:
        raise ValueError("original windows and eligible coupled forecasts disagree")
    started = perf_counter()
    scores = []
    for row in forecasts["rows"]:
        key = prior.key(row)
        native_row = truth[key]
        if (row["initial_basin"], row["cluster"]) != (native_row["initial_basin"], native_row["cluster"]):
            raise ValueError("independent evaluator initial-state provenance mismatch")
        onset = native_row["event_lead"]
        cdf = {name: a["cdf"] for name, a in row["arms"].items()}
        cdf.update(old_shared_attention=old[key]["arms"]["attention"]["cdf"],
                   old_shared_target4=old[key]["arms"]["target4"]["cdf"],
                   phase_alone=[r["cdf"] for r in standalone[key]["layouts"]["direct_chi1"]["methods"]["phase_mixture"]])
        metrics = {arm: scoring.scored_cdf(values, onset).tolist() for arm, values in cdf.items()}
        metrics["archived_var21"] = [native_row["scores"]["var21"]["onset_brier"]]
        direct = scoring.path_summary(np.asarray(native_row["future_rad"])[None])
        feedback = {arm: np.mean(a["feedback"], axis=0).tolist() for arm, a in row["arms"].items()}
        physics = {arm: [float(np.mean([t[k] for t in a["physical"]])) for k in (
            "core_transition_fraction", "mean_abs_circular_step")] for arm, a in row["arms"].items()}
        physics["truth"] = [direct["core_transition_fraction"], direct["mean_abs_circular_step"]]
        changes = {alt: row["arms"][alt]["mapping_sha256"] != row["arms"]["attention"]["mapping_sha256"]
                   for alt in ("pooled", "blind", "finite_search", "swapped_region")}
        intervention = [a != b for a, b in zip(row["arms"]["attention"]["path_sha256"],
                                             row["arms"]["attention_blocked"]["path_sha256"], strict=True)]
        scores.append(dict(**row_metadata(row), onset=onset, brier=metrics, physics=physics, feedback=feedback,
                           mean_prob05={arm: float(np.mean(np.asarray(values)[:, 4])) for arm, values in cdf.items()},
                           mean_prob49={arm: float(np.mean(np.asarray(values)[:, -1])) for arm, values in cdf.items()},
                           auxiliary={arm: a["operator"][-1] for arm, a in row["arms"].items() if len(a["operator"]) == 2},
                           aux_step={arm: float(np.mean(a["auxiliary_step"])) for arm, a in row["arms"].items()
                                     if a["auxiliary_step"]}, layout_changed=changes, intervention_path_changed=intervention))
    report = summary(scores, cfg)
    writez(RAW, scores)
    prior.coverage._write(SUMMARY, dict(config_sha256=DIGEST(CONFIG), fit_sha256=DIGEST(FIT),
        forecasts_sha256=DIGEST(PRED), scores_sha256=DIGEST(RAW), tracks=report,
        costs={**forecasts["costs"], "score_wall_s": perf_counter()-started}, failures=[]))
    print({k: v["means"] for k, v in report.items()}, flush=True)


def summary(rows, cfg):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["track"]][row["cluster"]].append(row)
    results = {}
    for track, clustered in groups.items():
        def average(fn):
            return np.asarray([np.mean([fn(row) for row in rs], axis=0) for rs in clustered.values()])

        bootstrap = np.random.default_rng(cfg["bootstrap_seed"]).integers(
            len(clustered), size=(cfg["bootstrap_draws"], len(clustered)))

        def paired(delta):
            return dict(delta=float(delta.mean()), ci95=np.quantile(delta[bootstrap].mean(axis=1), [.025, .975]).tolist())

        flat = [r for rs in clustered.values() for r in rs]
        arms = tuple(flat[0]["brier"])
        seeded = {arm: average(lambda r: r["brier"][arm]) for arm in arms}
        metric = {arm: r.mean(axis=-1) for arm, r in seeded.items()}
        mean_attn = metric["attention"]
        cases_swapped = {cluster: [r for r in rs if r["layout_changed"]["swapped_region"]]
                         for cluster, rs in clustered.items()}
        cases_swapped = {cluster: rs for cluster, rs in cases_swapped.items() if rs}
        swap = np.asarray([np.mean([np.mean(r["brier"]["attention"]) - np.mean(r["brier"]["swapped_region"])
                                   for r in rs]) for rs in cases_swapped.values()])
        if len(swap):
            pairing = np.random.default_rng(cfg["bootstrap_seed"]).integers(len(swap), size=(cfg["bootstrap_draws"], len(swap)))
            swapped_effect = dict(delta=float(swap.mean()), ci95=np.quantile(
                swap[pairing].mean(axis=-1), [.025, .975]).tolist())
        else:
            swapped_effect = None
        results[track] = dict(
            windows=len(flat), clusters=len(clustered), events=sum(r["onset"] is not None for r in flat),
            means={arm: float(val.mean()) for arm, val in metric.items()},
            by_seed={arm: val.mean(axis=0).tolist() for arm, val in seeded.items()},
            attention_minus={arm: paired(mean_attn - val) for arm, val in metric.items()},
            blocked_minus_target3=paired(metric["attention_blocked"] - metric["target3"]),
            target4_minus_target3=paired(metric["target4"] - metric["target3"]),
            feedback={arm: average(lambda r: r["feedback"][arm]).mean(axis=0).tolist() for arm in cfg["arms"]},
            physics={arm: average(lambda r: r["physics"][arm]).mean(axis=0).tolist() for arm in flat[0]["physics"]},
            observed_prob05=float(average(lambda r: r["onset"] is not None and r["onset"] <= 5).mean()),
            observed_prob49=float(average(lambda r: r["onset"] is not None).mean()),
            calibration05={arm: float(average(lambda r: r["mean_prob05"][arm]).mean()) for arm in flat[0]["mean_prob05"]},
            calibration49={arm: float(average(lambda r: r["mean_prob49"][arm]).mean()) for arm in flat[0]["mean_prob49"]},
            layout_changed={arm: sum(r["layout_changed"][arm] for r in flat) for arm in flat[0]["layout_changed"]},
            changed_paths=sum(sum(r["intervention_path_changed"]) for r in flat),
            attention_auxiliary=dict(Counter(r["auxiliary"]["attention"] for r in flat)),
            swap_changed_only=swapped_effect,
        )
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "fit", "forecast", "evaluate"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    try:
        if args.stage in ("fit", "forecast"):
            {"fit": train, "forecast": forecast}[args.stage](args.workers)
        else:
            {"freeze": freeze, "evaluate": score_rows}[args.stage]()
    except Exception:
        path = DEST / f"{args.stage}.failure.json"
        if not path.exists():
            prior.coverage._write(path, dict(traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
