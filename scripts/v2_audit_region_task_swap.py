"""Compare mappings after changing the target region within an ATLAS task family."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from prism.v2.region_proposer import RegionProposer
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_train_region_proposer as train
from scripts.v2_train_open_relational_projector import writez


def paired_scope(task):
    prediction = task["prediction"]
    moment = task.get("id", "").split("_")
    torsion_kind = moment[1] if moment[0] == "T02" and len(moment) > 1 else ""
    return (task["observable"]["op"], prediction["type"], prediction.get("direction"),
            prediction.get("threshold"), prediction.get("horizon_ns"), torsion_kind)


def main():
    config = train.frozen()
    fit_path = train.DEST / "fit.json"
    fit = train.read(fit_path)
    if fit["config_sha256"] != config["sha256"]:
        raise ValueError("wrong frozen checkpoint for task swaps")
    model = RegionProposer.from_state(fit["models"]["120"]["learned"]).ranker
    pairs = []
    for pack in train.packs(config["development"], config):
        groups = defaultdict(list)
        for r in pack["tasks"]:
            groups[r["family"], paired_scope(r["task"])].append(r)
        for (family, _), group in groups.items():
            if len(group) < 2:
                continue
            ordered = sorted(group, key=lambda r: json.dumps(r["task"]["observable"], sort_keys=True))
            if any(a["task"]["observable"] == b["task"]["observable"]
                   for a, b in zip(ordered[:-1], ordered[1:], strict=True)):
                raise ValueError("two supposed regions bind the same observable")
            routes = [int(model.predict(np.asarray(r["features"]["learned"], dtype="float32")).argmax())
                      for r in ordered]
            for i, (task, correct) in enumerate(zip(ordered, routes, strict=True)):
                other = (i + 1) % len(ordered)
                wrong = routes[other]
                values = {field: [task[field][a] for a in (correct, wrong)]
                          for field in ("geometry", "future", "closure", "loss")}
                pairs.append(dict(track=pack["track"], cluster=pack["cluster"], system=pack["system"],
                    replica=pack["replica"], family=family, task_sha256=task["task_sha256"],
                    swapped_task_sha256=ordered[other]["task_sha256"], chosen=[correct, wrong], correct_then_wrong=values))
    summary = {}
    for track in sorted({r["track"] for r in pairs}):
        for family in sorted({r["family"] for r in pairs if r["track"] == track}):
            rows = [r for r in pairs if r["family"] == family and r["track"] == track]
            by_cluster = defaultdict(list)
            for row in rows:
                by_cluster[row["cluster"]].append(row)
            grid = np.random.default_rng(config["bootstrap_seed"]).integers(
                len(by_cluster), size=(5000, len(by_cluster)))
            contrasts = {}
            for field in ("geometry", "future", "closure", "loss"):
                d = np.array([np.mean([r["correct_then_wrong"][field][0] - r["correct_then_wrong"][field][1]
                                       for r in group]) for group in by_cluster.values()])
                contrasts[field] = dict(mean=float(d.mean()), ci95=np.quantile(d[grid].mean(axis=1), [.025, .975]).tolist())
            summary[track + "/" + family] = dict(tasks=len(rows), clusters=len(by_cluster),
                distinct_choices=sum(r["chosen"][0] != r["chosen"][1] for r in rows), contrasts=contrasts)
    data = train.DEST / "task_region_swap.json.gz"
    if data.exists():
        raise FileExistsError(data)
    writez(data, pairs)
    coverage._write(train.DEST / "task_region_swap.json",
        dict(fit_sha256=train.file_hash(fit_path), raw_sha256=train.file_hash(data),
             script_sha256=train.file_hash(Path(__file__)), rows=len(pairs), tracks=summary,
             protocol="Post-training diagnostic. Rotate across distinct atom regions in each protein, family, "
                      "prediction type, direction, threshold, horizon and backbone torsion type at the same origin. "
                      "All risks are scored against the original task on the quarantined later block."))


if __name__ == "__main__":
    main()
