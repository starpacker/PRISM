"""Replay archived R1 physical region choices on independent native T04 replicas."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass, fields
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from time import perf_counter

import numpy as np

from prism.v2 import atlas
from prism.v2.operators import MappingSpec, Variable, execute
from prism.v2.relational_dynamics import generate_paths, load_model
from prism.v2.sidechain_proposer import expanded_bank
from prism.v2.taskspec import parse_task
from prism.v3.contact_region import ContactProbe, rank_transfer
from prism.v3.mixed_history_var import MixedHistoryVAR
from prism.v3.physical_var import generate_scalar_mixed
from prism.v3.region_library import RegionLibrary, physical_key
from scripts import v2_benchmark_atlas_contact_volatility as volatility
from scripts import v2_benchmark_atlas_context as seed_registry
from scripts import v3_atlas_conditional_auxiliary_t04 as contacts
from scripts import v3_audit_region_coverage as region
from scripts import v3_check_region_capacity as capacity

prior, native, write, digest = region.prior, region.native, region.write, region.digest
DEST = capacity.DEST.with_name("atlas_v3_t04_region_replica_v1")
CONFIG, FIT, FORECAST, SCORES, SUMMARY = (DEST / name for name in (
    "config.json", "fit.json.gz", "forecast.json.gz", "scores.json.gz", "summary.json"))
TRACKS = ("validation_replica", "validation_replica_3")
EXPECTED = dict.fromkeys(TRACKS, 1323)
SPATIAL = ("expanded", "replace_region", "matched", "sparse", "fold_ranked")
TARGET = ("target_short", "target5")
METHODS = ("mixed_var", "shared_step", "shared_path")
REFERENCE = ("rolling_a", "rolling_b", "direct_hgb", "native_var21")
SEEDS = volatility.controls.SEEDS
SHARED = contacts.parent.DEST / "dynamics.json"
MULTISTEP = DEST.with_name("atlas_relational_multistep_v2")
PATH_FITS = [MULTISTEP / f"seed_{i}.json" for i in (20261231, 20270101, 20270102)]
ROLLING = tuple(DEST.with_name(p) for p in ("atlas_t04_volatility_memory_v1", "atlas_t04_volatility_memory_seed2_v1"))
CONTRASTS = (("expanded", "replace_region"), ("matched", "sparse"), ("expanded", "target5"),
             ("expanded", "target_short"), ("matched", "target5"), ("fold_ranked", "target5"))


def roster():
    train = {c["cluster"]: c for c in native.frozen()["train"]}
    cohorts = [c for c in contacts.cohorts() if c["track"] in TRACKS]
    clusters = sorted({c["cluster"] for c in cohorts})
    if (len(clusters) != 30 or Counter(c["track"] for c in cohorts) != dict.fromkeys(TRACKS, 30)
            or any(c["replica"] != 1 or c["track"] != "train" for c in train.values())
            or len({c["xtc"] for c in cohorts} | {train[c]["xtc"] for c in clusters}) != 90):
        raise ValueError("registered native R2/R3 and R1 memberships disagree")
    return [train[c] for c in clusters], cohorts


def identity(c):
    return tuple(c[name] for name in contacts.CASE_FIELDS)


def freeze():
    if CONFIG.exists():
        raise FileExistsError(CONFIG)
    old, _ = capacity.registered()
    native_protocol = contacts.registered()
    train, dev = roster()
    paths = [Path(__file__), capacity.CONFIG, capacity.DECISIONS, region.DECISIONS, SHARED, *PATH_FITS, contacts.CONFIG,
             *(p.with_suffix(".fit.json") for p in ROLLING), *(Path(p) for p in old["sources"]),
             *(Path(f"prism/v{p}.py") for p in ("2/volatility_memory", "2/relational_dynamics", "3/contact_region",
                                               "3/mixed_history_var", "3/physical_var")),
             Path(volatility.__file__), Path(seed_registry.__file__), Path(contacts.__file__)]
    outcome = dict(native_protocol["outcomes_git_blobs"])
    outcome.update({str(p.with_suffix(".raw.json.gz")): contacts.git_blob(p.with_suffix(".raw.json.gz")) for p in ROLLING})
    write(CONFIG, dict(
        code_commit=prior.git("rev-parse", "HEAD"), sources={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in paths},
        clock=native_protocol["clock"], blocks=old["blocks"], seeds=SEEDS, draws=32, bootstrap_draws=5000,
        bootstrap_seed=old["seed"], training_case_identities=[identity(c) for c in train],
        development_case_identities=[identity(c) for c in dev], expected_windows=EXPECTED,
        brier_margin=.01, reversal_limit=.10, unresolved_limit=.50, min_material_query_pairs=20,
        methods=METHODS, arms=(*TARGET, *SPATIAL), paired_contrasts=CONTRASTS, outcomes_git_blobs=outcome,
        setup="Use already archived common-capacity choices. R2 and R3 are independently infused with native "
              "initialization prefixes. Report native denominator and archive-available subset by track. "
              "For missing R1 choices the expanded policy falls back to H5. Never inspect the current case's "
              "future for membership, mapping, readout, weights, normalization, or condition. No unseen/confirmation used.",
        operator_control="Replace physical binding with the archived same-operator disjoint counterpart, retain "
                         "the same target and history lengths. Compare also equal-search matched and sparse arms.",
        predictors="R1 per-layout full physical one-step VAR rolls scalar queues. The shared-step checkpoint is "
                   "the prior 120-R1 T03/T04 model. Shared-path reuses the three existing 30-R1 calibrated models. "
                   "The engines differ in training recipe and data; report scores without causal attribution to calibration alone. "
                   "Restore the strongest two archived target-only rolling models exactly at 24 bytes.",
        clocks="Each arm only retains its declared raw physical samples, with identical 2 ns observation and 5 ns forecast. "
               "R1 A-block representation ridge uses native targets but only retained initial histories as inputs. "
               "One-step VAR fits full R1 physical transitions without threshold, direction, or future event labels.",
        seeds_rule="Same native standardized target innovations across both rolling fits and all other arms. Reserve "
                   "four extra streams independent of the original two and order auxiliary operators deterministically.",
        metric="Native terminal event Brier, average over seeds then windows within each canonical cluster, "
               "aggregate clusters equally. Lower is better. Rank transfer by matched cluster and query. A material "
               "representation difference needs magnitude ≥0.01; sub-margin rollout differences are unresolved.",
    ))


def registered():
    cfg = native.read(CONFIG)
    if any(digest(Path(path)) != expected for path, expected in cfg["sources"].items()):
        raise ValueError("frozen physical crossover dependencies changed")
    train, dev = roster()
    if [list(identity(c)) for c in train] != cfg["training_case_identities"] or [list(identity(c)) for c in dev] != cfg["development_case_identities"]:
        raise ValueError("frozen crossover roster changed")
    return cfg, train, dev


def layout_sources():
    fitted = native.read_gzip(region.DECISIONS)["models"]
    cfg = native.read(capacity.CONFIG)
    mapping = {r["cluster"]: r for r in native.read_gzip(capacity.DECISIONS)["records"]}
    for key, record in mapping.items():
        h, order, ridge = region.HISTORY[fitted[str(cfg["folds"][key])]["fold_ranked"]["T04"]["history"]]
        h5 = cfg["probes"][str(cfg["folds"][key])]["T04"]
        if order != 1 or h5[0] != 1:
            raise ValueError("T04 registered transfer critic must retain its linear capacity")
        record["target_settings"] = {"target_short": (h, ridge), "target5": (5, h5[1])}
    return mapping


@dataclass(frozen=True)
class Layout:
    arm: str
    nodes: tuple
    lengths: tuple
    ridge: float

    @property
    def signature(self):
        return sha256(repr((self.nodes, self.lengths)).encode()).hexdigest()


def t04(case):
    return tuple(parse_task(q["task"]) for q in case["queries"] if q["family"] == "T04")


def layouts(reference, source, tasks):
    bank = expanded_bank(reference)
    if [region.encode_program(reference, c) for c in bank] != source["sparse"]:
        raise ValueError("frozen physical dictionary no longer matches the native PDB")
    library = RegionLibrary(reference)
    by_task = {row["task_hash"]: row for row in source["rows"] if row["family"] == "T04"}
    if set(by_task) != {task.hash for task in tasks}:
        raise ValueError("registered T04 task names, observables, or schedules changed across replicas")
    for task in tasks:
        row = by_task[task.hash]
        bound = {name: Layout(name, (task.observable,), (count,), ridge)
                 for name, (count, ridge) in source["target_settings"].items()}
        if row["status"] == "selected":
            augmented = library.augment(task, bank)
            if [region.encode_program(reference, c) for c in augmented[len(bank):]] != row["bank_additions"]:
                raise ValueError("registered T04 local library no longer binds")
            for arm in SPATIAL:
                if arm not in row["arms"]:
                    continue
                data = row["arms"][arm]
                (_, target_h), *rest = data["layout"]
                candidates = [(augmented[i-1], h) for i, h in rest]
                if [region.encode_program(reference, c) for c, _ in candidates] != data["programs"]:
                    raise ValueError("registered auxiliary addresses differ after binding")
                candidates.sort(key=lambda p: (p[0].node.op, repr(p[0].node)))
                nodes = (task.observable, *(c.node for c, _ in candidates))
                lengths = (target_h, *(h for _, h in candidates))
                mapping = MappingSpec(tuple(Variable(f"z{i}", n) for i, n in enumerate(nodes)))
                if (sum(lengths) != 5 or len({physical_key(n, reference) for n in nodes}) != len(nodes)
                        or not task.budget.allows(mapping, (max(lengths)-1) * .1)):
                    raise ValueError("unphysical or unmatched registered layout")
                bound[arm] = Layout(arm, nodes, lengths, float(data["probe"][1]))
            if "replace_region" in bound:
                left, right = bound["expanded"], bound["replace_region"]
                ext = lambda values: [(n.op, set(a for grp in contacts.parent._operand_supports(n, reference) for a in grp))
                                      for n in values.nodes[1:]]
                donor, alternate = ext(left), ext(right)
                if left.lengths != right.lengths or not any(all(a == b and x.isdisjoint(y) for (a, x), (b, y) in
                        zip(donor, possible, strict=True)) for possible in permutations(alternate)):
                    raise ValueError("archived replacement changed an operator or kept the original support")
        yield task, row, bound


def time_history(values, origins, h):
    return values[origins[:, None] - np.arange(h-1, -1, -1)]


def serialize(model):
    return {field.name: np.asarray(getattr(model, field.name)).tolist() for field in fields(model)}


def recover(model_class, data):
    return model_class(**{k: tuple(v) if k in ("kinds", "lengths") else np.asarray(v) for k, v in data.items()})


def fit_case(args):
    case, cfg, source = args
    start = perf_counter()
    reference = contacts.native.static_structure(case)
    replica, stride = native.kernel.geometry(native.deploy.source_root(), case)
    trajectory = atlas.build_structure(replica, np.arange(0, replica.n_frames, stride))
    target_origins = np.arange(*cfg["blocks"]["fit"])
    results, vars_, cache = {}, {}, {}
    for task, row, arms in layouts(reference, source, t04(case)):
        physical = region.program_traces((task.observable,), trajectory, cache)[0]
        origins, events = prior.responses("T04", task, physical, target_origins)
        if origins.tolist() != row["fit"]:
            raise ValueError("R1 A-block eligibility changed since candidate selection")
        routes = {}
        for name, arm in arms.items():
            route = arm.signature
            values = region.program_traces(arm.nodes, trajectory, cache)
            kinds = tuple(n.op for n in arm.nodes)
            if route not in vars_:
                vars_[route] = serialize(MixedHistoryVAR.fit(kinds, arm.lengths, values))
            model = None
            if len(origins) >= 12:
                observed = tuple(time_history(v, origins, h) for v, h in zip(values, arm.lengths, strict=True))
                model = serialize(ContactProbe.fit(kinds, observed, events[:, 0], ridge=arm.ridge))
            routes[name] = dict(physical_signature=route, probe=model, probe_train_origins=len(origins))
        results[task.hash] = routes
    return dict(cluster=case["cluster"], models=vars_, queries=results, frames=trajectory.n_frames,
                seconds=perf_counter()-start)


def fit(workers):
    if FIT.exists():
        raise FileExistsError(FIT)
    cfg, train, _ = registered()
    start = perf_counter()
    sources = layout_sources()
    fitted = prior.parallel(fit_case, ((c, cfg, sources[c["cluster"]]) for c in train), workers)
    native.writez(FIT, dict(config_sha256=digest(CONFIG), records=fitted, workers=workers, wall_s=perf_counter()-start,
                           worker_s=sum(r["seconds"] for r in fitted)))


def immutable(path):
    if contacts.git_blob(path) != prior.git("hash-object", str(path)):
        raise ValueError(f"{path} differs from its committed checkpoint")


def innovation_sets(ids, cfg):
    keys = seed_registry.forecast_seed_keys([volatility.controls._window_key(r) for r in ids])
    draws, horizon = cfg["draws"], cfg["clock"]["horizon_frames"]
    for seed in cfg["seeds"]:
        pair = seed_registry.forecast_innovations(keys, seed, horizon, 2, 1)
        remaining = np.stack([np.random.default_rng(np.random.SeedSequence([seed, key, 20270223])).normal(
             size=(draws, horizon, 4)) for key in keys])
        yield np.concatenate((pair, remaining), axis=-1)


def record_paths(task, paths):
    target = paths[..., 0]
    return dict(cdf=contacts.event_cdf(task, target).tolist(), sha256=sha256(paths.tobytes()).hexdigest(),
                physical=[float(target.mean()), float(target.std()), float(np.abs(np.diff(target)).mean())])


def forecast_case(args):
    case, cfg, source, trained, engines = args
    start = perf_counter()
    ref = contacts.native.static_structure(case)
    permitted, _, all_origins = contacts.read_permitted(case, ref, cfg["clock"])
    width = cfg["clock"]["observed_frames"]
    used, costs, rows, counts = {}, defaultdict(float), [], Counter()
    vars_ = {route: recover(MixedHistoryVAR, state) for route, state in trained["models"].items()}
    binding_start = perf_counter()
    queries = list(layouts(ref, source, t04(case)))
    binding_seconds = perf_counter() - binding_start
    for task, old, arms in queries:
        traced = region.program_traces((task.observable,), permitted, used)[0].reshape(len(all_origins), width)
        keep = np.asarray([contacts.eligible_prefix(task, p) for p in traced])
        if not keep.any():
            continue
        counts[old["status"]] += int(keep.sum())
        ids = [dict(zip(contacts.CASE_FIELDS, identity(case), strict=True), origin=int(i), query=task.id, task_sha256=task.hash,
                    direction=task.prediction.direction, layout_available=old["status"] == "selected", arms={})
               for i in np.asarray(all_origins)[keep]]
        inputs = list(innovation_sets(ids, cfg))
        target = traced[keep]
        rows.extend(ids)
        for arm in arms.values():
            projected = region.program_traces(arm.nodes, permitted, used)
            static = tuple(float(execute(n, ref)[0]) for n in arm.nodes)
            states = tuple(v.reshape(len(all_origins), width)[keep, -h:] for v, h in zip(projected, arm.lengths, strict=True))
            kinds = tuple(n.op for n in arm.nodes)
            saved = trained["queries"][task.hash][arm.arm]
            if (arm.signature != saved["physical_signature"] or not np.array_equal(states[0], target[:, -arm.lengths[0]:])
                    or (arm.arm != "target_short" and sum(v.shape[1] for v in states) != 5)):
                raise ValueError("physical layout, history, or budget changed across native replicas")
            working = vars_[arm.signature]
            if (working.kinds, working.lengths) != (kinds, arm.lengths):
                raise ValueError("fixed mixed VAR shape changed")
            representation = None if saved["probe"] is None else recover(ContactProbe, saved["probe"]).predict(kinds, states)
            physical_nodes = [contacts.parent.atom_snapshot(n, ref) for n in arm.nodes]
            static_bits = 8 * len(repr(arm.nodes).encode())
            for i, row in enumerate(ids):
                row["arms"][arm.arm] = dict(
                    signature=arm.signature, operator=kinds, physical_nodes=physical_nodes, retained_bytes=8*sum(arm.lengths),
                    static_program_bits=static_bits, histories=[v[i].tolist() for v in states],
                    representation=None if representation is None else float(representation[i]), forecasts={m: [] for m in METHODS})
            for s, eps in enumerate(inputs):
                for method in METHODS:
                    tick = perf_counter()
                    if method == "mixed_var":
                        paths = generate_scalar_mixed(working, states, eps[..., :len(working.offset)])
                    else:
                        paths = generate_paths(engines[method][s], kinds, states, static, innovations=eps[..., :len(kinds)])
                    costs[method, arm.arm] += perf_counter()-tick
                    for row, path in zip(ids, paths, strict=True):
                        row["arms"][arm.arm]["forecasts"][method].append(record_paths(task, path))
        for label, model in engines["rolling"].items():
            tick = perf_counter()
            for row in ids:
                row.setdefault("rolling", {})[label] = []
            for eps in inputs:
                paths = np.exp(model.generate_batch(np.log(target[..., None]), eps[..., :1]))
                for row, path in zip(ids, paths, strict=True):
                    row["rolling"][label].append(record_paths(task, path))
            costs[label, "target"] += perf_counter()-tick
    return dict(case=identity(case), rows=rows, missing=dict(counts), binding_s=binding_seconds, seconds=perf_counter()-start,
                rollout_s={f"{m}/{a}": duration for (m, a), duration in costs.items()})


def get_engines():
    rolling = {}
    for label, file in zip(REFERENCE[:2], ROLLING, strict=True):
        model = native.read(file.with_suffix(".fit.json"))
        rolling[label] = volatility.restored_models(model["dynamics"], model["volatility"])["rolling_volatility"]
        if rolling[label].cached_scalars != 3:
            raise ValueError("strong baseline no longer uses three scalar states")
    return dict(shared_step=[load_model(SHARED)]*len(SEEDS), shared_path=[load_model(p) for p in PATH_FITS], rolling=rolling)


def forecast(workers):
    if FORECAST.exists():
        raise FileExistsError(FORECAST)
    cfg, _, dev = registered()
    immutable(FIT)
    data = native.read_gzip(FIT)
    if data["config_sha256"] != digest(CONFIG):
        raise ValueError("model was fit on another registration")
    engines = get_engines()
    source, trained = layout_sources(), {c["cluster"]: c for c in data["records"]}
    tick = perf_counter()
    records = prior.parallel(forecast_case, ((c, cfg, source[c["cluster"]], trained[c["cluster"]], engines) for c in dev), workers)
    all_rows = [r for case in records for r in case["rows"]]
    if Counter(r["track"] for r in all_rows) != cfg["expected_windows"] or len({contacts.parent.key(r) for r in all_rows}) != len(all_rows):
        raise ValueError("native risk windows and frozen benchmark counts differ")
    native.writez(FORECAST, dict(config_sha256=digest(CONFIG), fit_sha256=digest(FIT), records=records, workers=workers,
                                 wall_s=perf_counter()-tick, worker_s=sum(r["seconds"] for r in records)))


def read_references(cfg):
    for path, value in cfg["outcomes_git_blobs"].items():
        if prior.git("hash-object", path) != value:
            raise ValueError(f"changed native reference blob {path}")
    outcome, comparisons, _ = contacts.locked_labels(contacts.registered())
    previous = {}
    for label, path in zip(REFERENCE[:2], ROLLING, strict=True):
        previous[label] = {contacts.parent.key(row): row for row in native.read_gzip(path.with_suffix(".raw.json.gz"))["rows"]
                           if row["track"] in TRACKS}
    return {key: (value, comparisons[key], {label: rows[key] for label, rows in previous.items()})
            for key, value in outcome.items() if key[0] in TRACKS}


def terminal(values, event):
    cdf = np.asarray([v["cdf"] for v in values], dtype=float)
    if (cdf.shape != (3, 49) or not np.isfinite(cdf).all() or cdf.min() < 0 or cdf.max() > 1
            or (np.diff(cdf, axis=-1) < 0).any()):
        raise ValueError("native T04 expects three valid 49-lead CDFs")
    return ((cdf[:, -1] - event)**2).tolist()


def evaluate(forecasts, reference):
    seen = set()
    max_rolling_delta = 0.
    rows = []
    for row in forecasts:
        key = contacts.parent.key(row)
        (onset, kind, cluster), archived, rolling = reference[key]
        if key in seen or cluster != row["cluster"] or (row["direction"] == "above") != (kind == "break"):
            raise ValueError("outcome identities do not match sealed physical predictions")
        seen.add(key)
        truth = onset is not None
        losses = {f"archived/{arm}": archived["scores"][source] for arm, source in
                  (("direct_hgb", "direct_hgb"), ("native_var21", "target_history_var"))}
        for label, info in rolling.items():
            if info["event_lead"] != onset:
                raise ValueError("rolling archive changed the native event")
            loss = terminal(row["rolling"][label], truth)
            original = np.asarray(info["seeded_cumulative"]["rolling_volatility"])[:, -1]
            current = np.asarray([p["cdf"][-1] for p in row["rolling"][label]])
            max_rolling_delta = max(max_rolling_delta, float(np.max(abs(original-current))))
            losses[f"archived/{label}"] = loss
        for label, record in row["arms"].items():
            for engine, values in record["forecasts"].items():
                losses[f"{engine}/{label}"] = terminal(values, truth)
            if (score := record["representation"]) is not None:
                losses[f"probe/{label}"] = (score - truth)**2
        for method in (*METHODS, "probe"):
            name = f"{method}/expanded_policy"
            effective = f"{method}/{'expanded' if 'expanded' in row['arms'] else 'target5'}"
            if effective in losses:
                losses[name] = losses[effective]
        rows.append(dict(key=key, track=row["track"], cluster=cluster, query=row["query"], direction=kind, event_lead=onset,
                         layout_available=row["layout_available"], brier=losses))
    if seen != set(reference) or max_rolling_delta > 1e-12:
        raise ValueError("full native risk coverage or exact strong-baseline replay failed")
    return rows, max_rolling_delta


def summarize(cfg, rows):
    tracks = {}
    for track in TRACKS:
        raw = [r for r in rows if r["track"] == track]
        both = [r for r in raw if "mixed_var/replace_region" in r["brier"]]
        measurements = {}
        for tag, selected in (("original_risk", raw), ("paired_region_available", both)):
            clusters = len({r["cluster"] for r in selected})
            if not clusters:
                raise ValueError("no paired independent windows")
            common_names = set.intersection(*(set(r["brier"]) for r in selected))
            names = sorted(common_names)
            averages = prior.equal_clusters((r["cluster"], [np.mean(r["brier"][k]) for k in names]) for r in selected)
            brier = dict(zip(names, averages.mean(0).tolist(), strict=True))
            seed = np.random.default_rng(cfg["bootstrap_seed"])
            idx = seed.integers(clusters, size=(cfg["bootstrap_draws"], clusters))
            contrasts = {}
            for method in (*METHODS, "probe"):
                tests = [(f"{method}/{a}", f"{method}/{b}") for a, b in CONTRASTS] if both is selected else [
                    (f"{method}/expanded_policy", f"{method}/target5")]
                if method != "probe":
                    tests += [(f"{method}/{'expanded' if both is selected else 'expanded_policy'}", f"archived/{arm}")
                              for arm in REFERENCE[:2]]
                for a, b in tests:
                    if {a, b} <= common_names:
                        d = averages[:, names.index(a)] - averages[:, names.index(b)]
                        ci = np.quantile(d[idx].mean(1), [.025, .975]).tolist()
                        contrasts[f"{a}-{b}"] = dict(delta=float(d.mean()), ci95=ci, clears_margin=ci[1] < -cfg["brier_margin"])
            measurements[tag] = dict(windows=len(selected), events=sum(r["event_lead"] is not None for r in selected),
                clusters=clusters, query_pairs=len({(r["cluster"], r["query"]) for r in selected}), means=brier, contrasts=contrasts)
        by_query = defaultdict(list)
        for row in both:
            by_query[row["cluster"], row["query"]].append(row)
        reference = [np.mean([r["brier"]["probe/expanded"]-r["brier"]["probe/replace_region"] for r in data])
                     for data in by_query.values()]
        ranking = {}
        for method in METHODS:
            differences = [np.mean([np.mean(r["brier"][f"{method}/expanded"])-np.mean(r["brier"][f"{method}/replace_region"])
                                    for r in data]) for data in by_query.values()]
            stat = rank_transfer(reference, differences, cfg["brier_margin"])
            stat["meets_rank_gate"] = (stat["material"] >= cfg["min_material_query_pairs"]
                and stat["reverse_fraction"] <= cfg["reversal_limit"]
                and stat["unresolved"]/stat["material"] <= cfg["unresolved_limit"])
            ranking[method] = stat
        tracks[track] = dict(subsets=measurements, representation_rank_transfer=ranking,
                             available_without_replacement=sum(r["layout_available"] for r in raw)-len(both))
    return tracks


def score():
    if SCORES.exists():
        raise FileExistsError(SCORES)
    cfg, _, _ = registered()
    for path in (CONFIG, FIT, FORECAST):
        immutable(path)
    raw = native.read_gzip(FORECAST)
    if (raw["config_sha256"], raw["fit_sha256"]) != (digest(CONFIG), digest(FIT)):
        raise ValueError("fit and trajectory archive lineage changed")
    start = perf_counter()
    rows, delta = evaluate((r for case in raw["records"] for r in case["rows"]), read_references(cfg))
    native.writez(SCORES, dict(forecast_sha256=digest(FORECAST), rows=rows))
    write(SUMMARY, dict(tracks=summarize(cfg, rows), forecast_sha256=digest(FORECAST), score_sha256=digest(SCORES),
        score_wall_s=perf_counter()-start, exact_rolling_replay_max_probability_error=delta))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "fit", "forecast", "score"))
    cli.add_argument("--workers", type=int, default=14)
    args = cli.parse_args()
    if args.stage in ("freeze", "score"):
        {"freeze": freeze, "score": score}[args.stage]()
    else:
        {"fit": fit, "forecast": forecast}[args.stage](args.workers)
