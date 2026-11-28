"""Audit frozen operator offers, physical counterfactuals and native scores."""

from argparse import ArgumentParser
import json
from collections import Counter, defaultdict
from time import perf_counter

import numpy as np

from scripts import v3_cross_factorized_coupled_phase as coupled
from scripts import v3_score_factorized_auxiliary as workflow


def verify_selection():
    config = workflow.experiment.registered()
    folder = workflow.DEST
    oof = workflow.read_gzip(folder / "held_r1_offers.json.gz")
    if len({(r["mode"], r["cluster"], r["task"]) for r in oof}) != 2508:
        raise ValueError("unexpected count of unique training policy offer vectors")
    for proposal in oof:
        if proposal["fold"] != config["folds"][proposal["cluster"]]:
            raise ValueError("out-of-fold source assignment changed")
        if len(set(proposal["operators"])) != len(proposal["candidate_indices"]):
            raise ValueError("each type requires one distinct native offer")
    archive = workflow.read_gzip(workflow.FORECAST)
    scored = {tuple(row["identity"]): row for row in workflow.read_gzip(folder / "scores.json.gz")}
    grouped = defaultdict(dict)
    checked = 0
    for row in archive["rows"]:
        key = workflow.parent.key(row)
        grouped[key[:3]][key] = row
        raw = scored[key]
        arms = row["arms"]
        selected = arms["factorized"]
        actual_kind = selected["operator"][1]
        evidence = row["evidence"]
        if (evidence["scores"][actual_kind] != max(evidence["scores"].values())
                or selected["candidate"] != evidence["offers"][actual_kind]["candidate"]):
            raise ValueError("chosen binding differs from its recorded operator/region trace")
        if any(arms[arm]["operator"] != selected["operator"] for arm in ("region_nearest", "region_swapped")):
            raise ValueError("physical region counterfactual changed the operator")
        for arm, data in arms.items():
            values = workflow.native_loss(row["family"], data, raw["onset"])
            np.testing.assert_array_equal(values, raw["scores"][arm])
            checked += 1
    previous, roster = workflow.parent.registered()
    sites = {(r["track"], r["system"], r["replica"]): r["queries"]
             for r in workflow.parent.base.read(workflow.parent.SITE_REGISTRY)["cases"]}
    cases = {(r["track"], r["system"], r["replica"]): r for r in roster["development"]}
    workflow.install(previous, True)
    replays = {}
    for track in sorted({key[0] for key in grouped}):
        key = min(index for index in grouped if index[0] == track)
        start = perf_counter()
        repeated, _, _ = workflow.forecast_case((cases[key], sites[key]))
        decoded = {workflow.parent.key(row): json.loads(json.dumps(row)) for row in repeated}
        if decoded != grouped[key]:
            raise ValueError(f"permitted native replay differs for {key}")
        replays[track] = dict(system=key[1], replica=key[2], windows=len(decoded), seconds=perf_counter()-start)
    return dict(checked_curves_and_probe_scores=checked, crossfit_queries=len(oof), native_replays=replays,
                forecast_sha256=workflow.parent.base.file_hash(workflow.FORECAST))


def verify_coupled():
    cfg = coupled.registered()
    previous = {workflow.parent.key(row): row for row in workflow.read_gzip(coupled.phase.PRED)["rows"]}
    current = workflow.read_gzip(coupled.FORECAST)["rows"]
    if previous.keys() != {workflow.parent.key(row) for row in current}:
        raise ValueError("coupled arm does not match the original T03 sites")
    diagnostics, same = Counter(), defaultdict(lambda: defaultdict(list))
    raw = {tuple(row["identity"]): row for row in workflow.read_gzip(coupled.DEST / "scores.json.gz")}
    selection_rows = {tuple(row["identity"]): row for row in workflow.read_gzip(workflow.DEST / "scores.json.gz")
                      if row["family"] == "T03"}
    for row in current:
        key = workflow.parent.key(row)
        for arm in ("target3", "target4"):
            if row["arms"][arm]["path_sha256"] != previous[key]["arms"][arm]["path_sha256"]:
                raise ValueError(f"crossed benchmark changed the matched phase baseline for {key}/{arm}")
            diagnostics[arm] += 1
        for arm in ("fixed_type", "region_swapped", "legacy_attention"):
            if not selection_rows[key]["same_binding"][arm]:
                score = raw[key]["scores"]
                same[key[0],arm][row["cluster"]].append(score["factorized"]-score[arm])
    sensitivity = {}
    for (track, arm), clusters in same.items():
        values = np.array([np.mean(scores) for scores in clusters.values()])
        draws = np.random.default_rng(cfg["bootstrap_seed"]).integers(len(values), size=(5000,len(values)))
        sensitivity.setdefault(track, {})[arm] = dict(windows=sum(map(len,clusters.values())), clusters=len(clusters),
            delta=float(values.mean()), ci95=np.quantile(values[draws].mean(1), [.025,.975]).tolist())
    return dict(same_physical_baseline_replays=dict(diagnostics), different_binding_sensitivity=sensitivity,
                forecast_sha256=workflow.parent.base.file_hash(coupled.FORECAST))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("selection", "coupled"))
    if parser.parse_args().stage == "selection":
        selection = verify_selection()
        workflow.parent.coverage._write(workflow.DEST / "audit.json", selection)
        print("verified", selection["checked_curves_and_probe_scores"], "arm scores", flush=True)
    else:
        phase = verify_coupled()
        workflow.parent.coverage._write(coupled.DEST / "audit.json", phase)
        print("verified coupled baseline paths", phase["same_physical_baseline_replays"], flush=True)
