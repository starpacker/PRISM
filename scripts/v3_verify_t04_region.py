"""Rebuild independent native T04 trajectories and reconcile both sealed crossovers."""

from collections import Counter

import numpy as np

from prism.v2.labels import label_future
from scripts import v3_reallocate_t04_history as history
from scripts import v3_replay_t04_region as base
from scripts.v3_verify_auxiliary_opportunity import compare_or_write, json_value


def native_label(case, row, reference):
    replica, stride = base.native.kernel.geometry(base.native.deploy.source_root(), case)
    task = next(t for t in base.t04(case) if t.id == row["query"])
    h = task.protocol.history_frames
    origin = row["origin"]
    frames = np.arange(origin-h+1, origin+task.horizon_frames+1) * stride
    coordinates = base.atlas.build_structure(replica, frames)
    values = base.execute(task.observable, coordinates)
    if not base.contacts.eligible_prefix(task, values[:h]) or task.hash != row["task_sha256"]:
        raise ValueError("native raw geometry changed fixed risk eligibility")
    truth = label_future(task, values, h-1)
    outcome = truth.event_frame-(h-1) if truth.event else None
    if outcome != reference[base.contacts.parent.key(row)][0][0]:
        raise ValueError("native coordinate label differs from sealed archive")
    return dict(origin=origin, task=row["query"], event_lead=outcome, target=values[h-1])


def archive_check(run, cfg, reference):
    d = base.native.read_gzip(run.FORECAST)
    scored = base.native.read_gzip(run.SCORES)
    summary = base.native.read(run.SUMMARY)
    if (scored["forecast_sha256"] != base.digest(run.FORECAST) or summary["score_sha256"] != base.digest(run.SCORES)
            or d["fit_sha256"] != base.digest(run.FIT)):
        raise ValueError("archived fit, forecast or score lineage differs")
    forecast_rows = (r for case in d["records"] for r in case["rows"])
    rebuilt, delta = base.evaluate(forecast_rows, reference)
    recorded = [{**r, "brier": {k: v for k, v in r["brier"].items() if not k.endswith("/old_history")}}
                for r in scored["rows"]]
    for r in recorded:
        r.pop("changed_history", None)
    if json_value(rebuilt) != recorded or delta != 0.0:
        raise ValueError("native score trajectories or archived baseline differ")
    for track, result in base.summarize(cfg, scored["rows"]).items():
        keys = ("subsets", "representation_rank_transfer", "available_without_replacement")
        if {key: summary["tracks"][track][key] for key in keys} != result:
            raise ValueError("tracked sequence-cluster comparison changed")
    fits = {r["cluster"]: r for r in base.native.read_gzip(run.FIT)["records"]}
    return fits, d["records"]


def verify():
    cfg, train, dev = base.registered()
    cfg_hist, _, _ = history.registered()
    label = base.read_references(cfg)
    if any(old["event_lead"] != onset for (onset, _, _), old, _ in label.values()):
        raise ValueError("archived comparator and independent evaluator disagree on event labels")
    fits, forecasts = archive_check(base, cfg, label)
    temporal, alternate = archive_check(history, cfg_hist, label)
    old = {tuple(r["key"]): r["brier"] for r in base.native.read_gzip(base.SCORES)["rows"]}
    for row in base.native.read_gzip(history.SCORES)["rows"]:
        for method in (*base.METHODS, "probe"):
            if f"{method}/old_history" in row["brier"]:
                if row["brier"][f"{method}/old_history"] != old[tuple(row["key"])][f"{method}/expanded"]:
                    raise ValueError("same-layout memory comparison changed its original history baseline")
    sources, slots = base.layout_sources(), history.apply_allocations()
    engines = base.get_engines()
    replays, varied = [], []
    checked = Counter()
    for track in base.TRACKS:
        idx = next(i for i, c in enumerate(dev) if c["track"] == track
                   and any("expanded" in r["arms"] for r in forecasts[i]["rows"]))
        case = dev[idx]
        cluster = case["cluster"]
        for data, configs, states, bound in ((forecasts, cfg, fits, sources), (alternate, cfg_hist, temporal, slots)):
            old = data[idx]
            new = base.forecast_case((case, configs, bound[cluster], states[cluster], engines))
            if json_value(new["rows"]) != old["rows"]:
                raise ValueError("full native initial-condition replay changed a prediction")
            checked["native_path_seed_hashes"] += sum(len(base.SEEDS) * (len(base.METHODS)*len(r["arms"])+2)
                                                        for r in new["rows"])
        labels = []
        for direction in ("above", "below"):
            row = next((r for r in forecasts[idx]["rows"] if r["direction"] == direction and "expanded" in r["arms"]), None)
            if row is not None:
                labels.append(native_label(case, row, label))
        replays.append(dict(track=track, cluster=cluster, windows=len(forecasts[idx]["rows"]), labels=labels))
        am = base.native.read_gzip(history.CHOICES)["records"]
        case_r1 = next(c for c in train if c["cluster"] == cluster)
        a = history.select_case((case_r1, cfg_hist, sources[cluster]))
        if json_value(a["tasks"]) != next(c["tasks"] for c in am if c["cluster"] == cluster):
            raise ValueError("chronological R1 allocation choices did not replay")
        varied.append(dict(cluster=cluster, allocation_queries=len(a["tasks"])))
    checked["all_original_risk_windows"] = len(label)
    checked["all_rolling_terminal_draw_estimates"] = len(label) * 3 * 2
    compare_or_write(history.DEST / "audit.json", dict(exact_replays=replays, chronological_replays=varied, checks=checked))


if __name__ == "__main__":
    verify()
