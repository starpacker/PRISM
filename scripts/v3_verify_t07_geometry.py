"""Replay the sealed T07 group estimates and sample native coordinate provenance."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

from scripts import v3_audit_t07_geometry as trial
from scripts.v3_verify_auxiliary_opportunity import compare_or_write, json_value


def verify():
    cfg, protocol, train = trial.registered()
    prefix, forecasts, scores = (trial.native.read_gzip(p) for p in (trial.PREFIX, trial.PRED, trial.SCORE))
    report = trial.native.read(trial.SUMMARY)
    if (forecasts["prefix_sha256"] != trial.digest(trial.PREFIX)
            or scores["predictions_sha256"] != trial.digest(trial.PRED)
            or report["scores_sha256"] != trial.digest(trial.SCORE)
            or report["tracks"] != trial.analyze(cfg, scores["rows"])):
        raise ValueError("sealed native aggregate scores differ")
    labels = trial.locked_label_index()
    scores_by_key = {tuple(r["key"]): r for r in scores["rows"]}
    if len(scores_by_key) != len(scores["rows"]) or set(scores_by_key) != set(labels):
        raise ValueError("the native Brier denominator does not replay")
    folds = cfg["sequence_folds"]
    bound, covered = Counter(), Counter()
    for case in prefix["records"]:
        for pair in (p for batch in case["programs"].values() for p in batch):
            for a, b in zip(pair["primary"], pair["alternate"], strict=True):
                left, right = ({tuple(k[0]) for k in group} for group in (a, b))
                if len(left) != len(right) or (left != right and left & right):
                    raise ValueError("same-operator counterpart substitutes unrelated support size or shares replaced atoms")
            if pair["primary"] == pair["alternate"] or pair["address_count"] != pair["alternate_address_count"]:
                raise ValueError("physical counterpart is not a distinct equal-sized binding")
            bound[pair["op"]] += 1
    for temp in cfg["temperatures"]:
        corp = trial.assemble(prefix["records"], temp)
        for record in (r for r in forecasts["records"] if r["temperature_k"] == temp):
            test = trial.select_rows(corp, folds, {record["held"]})
            if (json_value(test["ids"]) != record["test_ids"] or set(record["test_groups"]) & set(record["fit_groups"])
                    or any(folds[k] == record["held"] for k in record["fit_groups"])):
                raise ValueError("held sequence fold shares a training source")
            model_file = Path(record["model"])
            if trial.digest(model_file) != record["model_sha256"]:
                raise ValueError("trained probability probe checkpoint differs")
            model = joblib.load(model_file)
            if (int(np.argmin(record["calibration_target_risk"])) != model["memory"]
                    or tuple(np.unravel_index(np.argmin(record["calibration_geometry_risk"]), (2, len(trial.ROLES)))) != model["finite"]):
                raise ValueError("selected fixed controls do not follow their calibration fold")
            replayed, allocated = trial.predictions_for_holdout(test,
                trial.probabilities(model["fitted"], test, interventions=True), model["memory"], model["finite"], model["rank"])
            if json_value(allocated) != record["actions"]:
                raise ValueError("frozen region choices changed on replay")
            for arm, values in replayed.items():
                np.testing.assert_array_equal(values, record["prediction"][arm])
                expected = [scores_by_key[k]["loss"][arm] for k in test["ids"]]
                truth = np.array([labels[k] is not None for k in test["ids"]], dtype=bool)
                np.testing.assert_allclose((values-truth)**2, expected, atol=2e-16, rtol=0)
                covered["window_arm_replays"] += len(values)
            covered["model_replays"] += 1

    representatives = []
    for idx in (0, len(train)//2, len(train)-1):
        original = prefix["records"][idx]
        fresh = trial.extract_case((train[idx], cfg, protocol))
        if any(json_value(fresh[k]) != original[k] for k in ("programs", "sources", "projected_frames")):
            raise ValueError("original HDF5 permitted frames changed geometry or residue identities")
        for source, dssp in trial.t07.native_series(trial.root(), train[idx], protocol):
            raw = next(d for d in fresh["sources"] if d["replica"] == source["replica"] and
                        d["temperature_k"] == source["temperature_k"])
            starts = trial.t07.origin_grid(protocol, "train", len(dssp))
            criteria = {r["query"]:r for r in train[idx]["queries"] if not r["heldout_query"]}
            for entry in raw["queries"]:
                trace = trial.t07.regional_loss(dssp, criteria[entry["query"]])
                expected = trial.t07.event_labels(trace, starts, int(cfg["horizon_ns"]/cfg["resolution_ns"]))
                onsets = dict(expected["positive_onset_frames"])
                if entry["origins"] != expected["eligible_origins"]:
                    raise ValueError("future evaluator changed native risk eligibility")
                for origin in entry["origins"]:
                    key = train[idx]["cluster"], source["temperature_k"], source["replica"], entry["query"], origin
                    if labels[key] != onsets.get(origin):
                        raise ValueError("archived T07 onset differs from native DSSP")
                    covered["native_window_replays"] += 1
        representatives.append(train[idx]["cluster"])
    compare_or_write(trial.DEST / "audit.json", dict(checks=covered, atom_bound_by_operator=bound, native_replays=representatives))


def verify_backbone():
    from scripts import v3_audit_t07_backbone as context

    cfg, _, train = context.registered()
    old, new = (trial.native.read_gzip(run.PREFIX)["records"] for run in (trial,context))
    predictions = trial.native.read_gzip(context.PRED)
    scores = trial.native.read_gzip(context.SCORE)
    summary = trial.native.read(context.SUMMARY)
    if (predictions["prefix_sha256"] != trial.digest(context.PREFIX)
            or scores["predictions_sha256"] != trial.digest(context.PRED)
            or summary["scores_sha256"] != trial.digest(context.SCORE)
            or summary["tracks"] != trial.analyze(cfg,scores["rows"])):
        raise ValueError("sealed backbone probability and score lineage does not replay")
    counts = Counter()
    old_scores = {tuple(r["key"]):r for r in trial.native.read_gzip(trial.SCORE)["rows"]}
    index = {tuple(r["key"]):r for r in scores["rows"]}
    if len(index) != len(scores["rows"]) or set(old_scores) != set(index):
        raise ValueError("native labels or risk denominator changed between geometry experiments")
    for key, row in index.items():
        earlier = old_scores[key]
        if row["onset"] != earlier["onset"] or any(row["loss"][a] != earlier["loss"][a]
                                                  for a in ("target3","target_tuned","global_rg")):
            raise ValueError("original geometry control cannot be exactly compared")
        counts["paired_unchanged_target_control_windows"] += 1
    for temp in cfg["temperatures"]:
        data = context.assemble(old,new,temp)
        for block in (x for x in predictions["records"] if x["temperature_k"]==temp):
            held = block["held"]
            current = trial.select_rows(data,cfg["sequence_folds"],{held})
            if json_value(current["ids"]) != block["test_ids"] or any(cfg["sequence_folds"][c]==held for c in block["fit_groups"]):
                raise ValueError("backbone fold formation changed since the fit")
            path = Path(block["model"])
            if trial.digest(path) != block["model_sha256"]:
                raise ValueError("model file no longer matches the sealed predictor")
            fit = joblib.load(path)
            p, action = context.predict_holdout(current,trial.probabilities(fit["trained"],current,interventions=True),
                                                fit["memory"],fit["finite"],fit["rank"])
            if json_value(action) != block["actions"]:
                raise ValueError("frozen backbone layout does not replay")
            for key, vector in p.items():
                np.testing.assert_array_equal(vector,block["prediction"][key])
                counts["window_arm_replays"] += len(vector)
            counts["model_replays"] += 1
    roots = []
    for i in (0,len(train)//2,len(train)-1):
        fresh = context.extract_case((train[i],old[i]))
        if json_value(fresh["programs"]) != new[i]["programs"] or json_value(fresh["sources"]) != new[i]["sources"]:
            raise ValueError("named backbone atoms or native prefix geometries changed")
        roots.append(fresh["cluster"])
    operators = Counter((p["op"],p["role"]) for d in new for q in d["programs"].values() for p in q)
    compare_or_write(context.DEST/"audit.json",dict(checks=counts,native_replays=roots,
                       typed_pairs={f"{o}/{r}":n for (o,r),n in sorted(operators.items())}))


def verify_wide():
    from scripts import v3_audit_t07_backbone as context
    from scripts import v3_audit_t07_wide as wide

    cfg = wide.registered()
    outcomes = trial.locked_label_index()
    library, atomic = (trial.native.read_gzip(run.PREFIX)["records"] for run in (trial,context))
    data = trial.native.read_gzip(wide.PRED)
    scores = trial.native.read_gzip(wide.SCORE)
    summary = trial.native.read(wide.SUMMARY)
    index = {tuple(r["key"]):r for r in scores["rows"]}
    if (set(index) != set(outcomes) or summary["score_sha256"] != trial.digest(wide.SCORE)
            or summary["prediction_sha256"] != trial.digest(wide.PRED)
            or summary["tracks"] != json_value(wide.summarize(cfg,scores["rows"]))):
        raise ValueError("wide held-fold aggregate score or lineage changed")
    earlier = {tuple(r["key"]):r["loss"]["target3"] for r in trial.native.read_gzip(trial.SCORE)["rows"]}
    checks = Counter()
    for t in cfg["temperatures"]:
        corpus = wide.assemble(library,atomic,t)
        for item in (r for r in data["records"] if r["temperature_k"]==t):
            test = trial.select_rows(corpus,cfg["sequence_folds"],{item["fold"]})
            path = Path(item["model"])
            if trial.digest(path) != item["model_sha256"] or json_value(test["ids"]) != item["test_ids"]:
                raise ValueError("wide predictor snapshot or held fold changed")
            model = joblib.load(path)
            p = dict(static_mapping=model["static"].predict_proba(test["static"])[:,1],
                     wide_geometry=model["wide"].predict_proba(test["wide"])[:,1],
                     wide_swap=model["wide"].predict_proba(test["swapped"])[:,1])
            for a,x in p.items():
                np.testing.assert_array_equal(x,item["prediction"][a])
                checks["window_arm_replays"] += len(x)
            for k in test["ids"]:
                if index[k]["brier"]["target3"] != earlier[k] or outcomes[k] != index[k]["onset"]:
                    raise ValueError("wide geometry changed original scores or labels")
                checks["exact_original_target_window"] += 1
            checks["model_replays"] += 1
    compare_or_write(wide.DEST/"audit.json",dict(checks=checks))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--backbone",action="store_true")
    choice.add_argument("--wide",action="store_true")
    args = parser.parse_args()
    if args.backbone:
        verify_backbone()
    elif args.wide:
        verify_wide()
    else:
        verify()
