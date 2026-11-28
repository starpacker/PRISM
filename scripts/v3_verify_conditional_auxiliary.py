"""Recompute sealed auxiliary scores and replay native permitted prefixes."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from scripts import v3_atlas_conditional_aux_event_probe as probe
from scripts import v3_atlas_conditional_auxiliary as layouts


def verify():
    cfg, roster = layouts.registered()
    path = layouts.DEST / "forecast.json.gz"
    archive = layouts.read_gzip(path)
    scored = {tuple(row["identity"]): row for row in layouts.read_gzip(layouts.DEST / "scores.json.gz")}
    represented = {tuple(row["identity"]): row for row in layouts.read_gzip(probe.DEST / "scores.json.gz")}
    by_case = defaultdict(dict)
    counts = defaultdict(Counter)
    changed = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    checks = 0
    for row in archive["rows"]:
        key = layouts.key(row)
        by_case[key[:3]][key] = row
        score = scored[key]
        held = represented[key]
        retained = row["arms"]["target3"]["target_history"]
        for arm, entry in row["arms"].items():
            if (entry["retained_bytes"] != (24 if arm == "target3" else 32)
                    or entry["target_history"][-3:] != retained or len(entry["path_sha256"]) != 3):
                raise ValueError(f"invalid physical retention for {key}/{arm}")
            brier = layouts.scored_cdf(entry["cdf"], score["event_lead"])
            np.testing.assert_array_equal(brier, score["scores"][arm])
            checks += 1
        counts[key[0]][row["arms"]["attention"]["operator"][1]] += 1
        for arm in ("swapped_region", "blind", "pooled", "finite_search"):
            if not score["same_binding"][arm]:
                changed[key[0]][arm][row["cluster"]].append([
                    np.mean(score["scores"]["attention"]) - np.mean(score["scores"][arm]),
                    held["scores"]["attention"] - held["scores"][arm],
                ])
    replays = {}
    layouts.install(cfg, True)
    registry = {(c["track"], c["system"], c["replica"]): c["queries"]
                for c in layouts.base.read(layouts.SITE_REGISTRY)["cases"] if c["track"] != "train"}
    cases = {(c["track"], c["system"], c["replica"]): c for c in roster["development"]}
    for track in sorted({key[0] for key in by_case}):
        key = min(k for k in by_case if k[0] == track)
        rows = layouts.forecast_case((cases[key], registry[key]))[0]
        native = {layouts.key(row): json.loads(json.dumps(row)) for row in rows}
        if native != by_case[key]:
            raise ValueError(f"native prefix replay changed generated paths or scores for {key}")
        replays[track] = dict(system=key[1], replica=key[2], windows=len(native),
                              arm_forecasts=len(native) * len(layouts.ARMS))
    sensitivity = {}
    for track, controls in changed.items():
        sensitivity[track] = {}
        for arm, clusters in controls.items():
            means = np.array([np.mean(row, axis=0) for row in clusters.values()])
            draws = np.random.default_rng(20261206).integers(len(means), size=(5000, len(means)))
            sensitivity[track][arm] = dict(windows=sum(map(len, clusters.values())), clusters=len(means),
                delta=means.mean(axis=0).tolist(),
                ci95=np.quantile(means[draws].mean(axis=1), [.025, .975], axis=0).T.tolist())
    return dict(checked_arm_cdfs_and_briers=checks, windows=len(scored), native_prefix_replay=replays,
                attention_operator_counts=dict(counts), change_only_sensitivity_order=["rollout_brier", "representation_brier"],
                change_only_sensitivity=sensitivity, forecast_sha256=layouts.base.file_hash(path))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=layouts.DEST / "audit.json")
    result = verify()
    layouts.coverage._write(parser.parse_args().out, result)
    print(f"Verified {result['checked_arm_cdfs_and_briers']} curves and scores, and replayed {result['native_prefix_replay']}",
          flush=True)
