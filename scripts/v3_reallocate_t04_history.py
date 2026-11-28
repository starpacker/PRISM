"""Test whether longer auxiliary histories recover T04 signal at the same storage."""

from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from prism.v3.contact_region import ContactProbe
from scripts import v3_replay_t04_region as base

native, prior, digest, write = base.native, base.prior, base.digest, base.write
DEST = base.DEST.with_name("atlas_v3_t04_region_history_v1")
CONFIG, CHOICES, FIT, FORECAST, SCORES, SUMMARY = (DEST/name for name in (
    "config.json", "allocations.json.gz", "fit.json.gz", "forecast.json.gz", "scores.json.gz", "summary.json"))


def history_allocations(n_aux):
    if n_aux not in (1, 2):
        raise ValueError("contact history diagnostic admits one or two auxiliaries")
    return tuple((h, *aux) for h in range(2, 5) for aux in product(range(1, 4), repeat=n_aux) if h+sum(aux) == 5)


def freeze():
    cfg, _, _ = base.registered()
    assets = [Path(__file__), base.CONFIG, base.FIT, base.FORECAST, *map(Path, cfg["sources"])]
    cfg.update(code_commit=prior.git("rev-parse", "HEAD"), history_menu={n: history_allocations(n) for n in (1, 2)},
        sources={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in assets},
        estimand="Select memory allocations on A/B of R1 only, retaining identical physical programs. "
                 "Target keeps at least two samples, each auxiliary keeps at least one, exactly 40 bytes total. "
                 "Train the same three engines or restore their fixed snapshots, compare with previous exact same-layout "
                 "history and apply the chosen lengths to the matched replacement. R2/R3 used only after sealing.",
        selection="Use the same linear representation critic. Choose on the B-block risk, prefer the original allocation "
                  "on an exact tie. Candidate programs were already chosen on B so R1 B score is descriptive only.")
    write(CONFIG, cfg)


def registered():
    cfg = native.read(CONFIG)
    if any(digest(Path(p)) != h for p, h in cfg["sources"].items()):
        raise ValueError("history crossover inputs changed")
    return cfg, *base.roster()


def select_case(args):
    case, cfg, source = args
    started = perf_counter()
    ref, trajectory, _, origins, _ = prior.structure(case, dict(cfg, observed_frames=21, horizon_frames=50), blocks="select")
    obs_by_task = {h: data for h, data in ((row["task_hash"], row) for row in source["rows"] if row["family"] == "T04")}
    archive = {}
    traces = {}
    for task, old, fitted in base.layouts(ref, source, base.t04(case)):
        if "expanded" not in fitted:
            continue
        layout = fitted["expanded"]
        values = base.region.program_traces(layout.nodes, trajectory, traces)
        kinds = tuple(n.op for n in layout.nodes)
        fit, label_fit = prior.responses("T04", task, values[0], origins["fit"])
        select, label_select = prior.responses("T04", task, values[0], origins["select"])
        if fit.tolist() != old["fit"] or select.tolist() != old["select"]:
            raise ValueError("allocation fit or validation outcomes changed")
        menu = history_allocations(len(kinds)-1)
        scores = []
        for lengths in menu:
            left, right = [tuple(base.time_history(series, times, h) for series, h in zip(values, lengths, strict=True))
                           for times in (fit, select)]
            probe = ContactProbe.fit(kinds, left, label_fit[:, 0], ridge=layout.ridge)
            probabilities = probe.predict(kinds, right)
            scores.append(float(np.mean((probabilities-label_select[:, 0])**2)))
        selected = min(range(len(menu)), key=lambda i: (scores[i], menu[i] != layout.lengths, i))
        arms = obs_by_task[task.hash]["arms"]
        order = lambda j, name: (arms[name]["programs"][j]["kind"], arms[name]["programs"][j]["program"])
        overrides = {}
        for name in ("expanded", "replace_region"):
            if name not in arms:
                continue
            remap = sorted(range(len(kinds)-1), key=lambda j: order(j, name))
            lengths = dict(zip(remap, menu[selected][1:], strict=True))
            overrides[name] = [(0, menu[selected][0]), *((i, lengths[j]) for j, (i, _) in enumerate(arms[name]["layout"][1:]))]
        archive[task.hash] = dict(before=layout.lengths, after=menu[selected], menu=menu, B_brier=scores, overrides=overrides)
    return dict(cluster=case["cluster"], tasks=archive, seconds=perf_counter()-started)


def select(workers):
    cfg, train, _ = registered()
    source = base.layout_sources()
    tick = perf_counter()
    rows = prior.parallel(select_case, ((c, cfg, source[c["cluster"]]) for c in train), workers)
    native.writez(CHOICES, dict(config_sha256=digest(CONFIG), records=rows, wall_s=perf_counter()-tick))


def apply_allocations():
    base.immutable(CHOICES)
    document = native.read_gzip(CHOICES)
    if document["config_sha256"] != digest(CONFIG):
        raise ValueError("storage allocations belong to another protocol")
    source = base.layout_sources()
    for c in document["records"]:
        for row in source[c["cluster"]]["rows"]:
            if row["task_hash"] in c["tasks"]:
                settings = c["tasks"][row["task_hash"]]["overrides"]
                row["arms"] = {arm: dict(row["arms"][arm], layout=values) for arm, values in settings.items()}
    return source


def fit(workers):
    cfg, train, _ = registered()
    source = apply_allocations()
    tick = perf_counter()
    result = prior.parallel(base.fit_case, ((c, cfg, source[c["cluster"]]) for c in train), workers)
    native.writez(FIT, dict(config_sha256=digest(CONFIG), choices_sha256=digest(CHOICES), records=result, workers=workers,
                           wall_s=perf_counter()-tick, worker_s=sum(r["seconds"] for r in result)))


def forecast(workers):
    cfg, _, dev = registered()
    base.immutable(FIT)
    artifact = native.read_gzip(FIT)
    if (artifact["config_sha256"], artifact["choices_sha256"]) != (digest(CONFIG), digest(CHOICES)):
        raise ValueError("new layout/replay fit mismatch")
    fits = {p["cluster"]: p for p in artifact["records"]}
    catalog, engines = apply_allocations(), base.get_engines()
    tick = perf_counter()
    records = prior.parallel(base.forecast_case, ((c, cfg, catalog[c["cluster"]], fits[c["cluster"]], engines) for c in dev), workers)
    if Counter(r["track"] for d in records for r in d["rows"]) != cfg["expected_windows"]:
        raise ValueError("reallocation changed the independent native risk-set denominator")
    native.writez(FORECAST, dict(fit_sha256=digest(FIT), choices_sha256=digest(CHOICES), records=records, workers=workers,
                               wall_s=perf_counter()-tick, worker_s=sum(r["seconds"] for r in records)))


def score():
    cfg, _, _ = registered()
    for asset in (FORECAST, FIT, CHOICES):
        base.immutable(asset)
    p = native.read_gzip(FORECAST)
    if (p["fit_sha256"], p["choices_sha256"]) != (digest(FIT), digest(CHOICES)):
        raise ValueError("incorrect history forecast lineage")
    reference = base.read_references(cfg)
    old = {base.contacts.parent.key(row): row for c in native.read_gzip(base.FORECAST)["records"] for row in c["rows"]}
    updated = [row for c in p["records"] for row in c["rows"]]
    rows, parity = base.evaluate(updated, reference)
    methods = (*base.METHODS, "probe")
    checks = Counter()
    for new, result in zip(updated, rows, strict=True):
        key = tuple(result["key"])
        original = old[key]
        for arm in (*base.TARGET, "expanded", "replace_region"):
            if arm not in new["arms"]:
                continue
            a, b = original["arms"][arm], new["arms"][arm]
            if a["physical_nodes"] != b["physical_nodes"] or a["operator"] != b["operator"]:
                raise ValueError("history search changed a physical variable")
            if a["signature"] == b["signature"]:
                for method in base.METHODS:
                    if a["forecasts"][method] != b["forecasts"][method]:
                        raise ValueError("identical histories produced different generated paths")
                checks[arm] += 1
        if "expanded" in new["arms"]:
            result["changed_history"] = original["arms"]["expanded"]["signature"] != new["arms"]["expanded"]["signature"]
            event = result["event_lead"] is not None
            item = original["arms"]["expanded"]
            for method in methods:
                if method == "probe":
                    loss = (item["representation"]-event)**2
                else:
                    loss = base.terminal(item["forecasts"][method], event)
                result["brier"][f"{method}/old_history"] = loss
    tracks = base.summarize(cfg, rows)
    for track, measurements in tracks.items():
        scope = [r for r in rows if r["track"] == track and "changed_history" in r]
        comparisons = {}
        for sample, group in (("all_archive_available", scope), ("history_changed", [r for r in scope if r["changed_history"]])):
            if not group:
                continue
            data = prior.equal_clusters((r["cluster"], [np.mean(r["brier"][f"{m}/expanded"]) -
                                      np.mean(r["brier"][f"{m}/old_history"]) for m in methods]) for r in group)
            rng = np.random.default_rng(cfg["bootstrap_seed"])
            draws = data[rng.integers(len(data), size=(cfg["bootstrap_draws"], len(data)))].mean(axis=1)
            comparisons[sample] = dict(windows=len(group), clusters=len(data), contrasts={name: dict(delta=float(data[:,i].mean()),
                ci95=np.quantile(draws[:,i], [.025,.975]).tolist()) for i, name in enumerate(methods)})
        measurements["same_physical_map_time_reallocation"] = comparisons
    native.writez(SCORES, dict(rows=rows, forecast_sha256=digest(FORECAST)))
    write(SUMMARY, dict(tracks=tracks, exact_fixed_layout_windows=checks, exact_rolling_replay_max_probability_error=parity,
         forecast_sha256=digest(FORECAST), score_sha256=digest(SCORES)))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "select", "fit", "forecast", "score"))
    cli.add_argument("--workers", type=int, default=16)
    args = cli.parse_args()
    if args.stage in ("freeze", "score"):
        {"freeze": freeze, "score": score}[args.stage]()
    else:
        {"select": select, "fit": fit, "forecast": forecast}[args.stage](args.workers)
