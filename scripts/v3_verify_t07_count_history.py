"""Verify sealed T07 count-history models after canonical JSON serialization."""

from argparse import ArgumentParser
import json
from pathlib import Path

from scripts import v3_rollout_t07_count_history as run


def verify(workers):
    cfg, prediction = run.registered(), run.checked()
    run.committed(run.RAW, run.SUMMARY)
    groups = paths = 0
    for saved, fresh in zip(prediction["folds"], run.folds(cfg, workers, False), strict=True):
        metadata, models, records = fresh
        fitted = run.readz(Path(saved["model"]))["models"]
        if any(saved[k] != v for k, v in metadata.items()) or records != saved["rows"]:
            raise ValueError("T07 physical calibration or path projection changed")
        # The count table builder uses (offset, count) tuples, which JSON writes as lists.
        if json.loads(json.dumps(models)) != fitted:
            raise ValueError("T07 fitted transition table changed")
        groups += len(records)
        paths += len(records) * len(run.ARMS) * len(cfg["seeds"])
    rows = run.score_rows(cfg, prediction)
    if rows != run.readz(run.RAW) or run.summarize(cfg, rows) != run.read(run.SUMMARY)["tracks"]:
        raise ValueError("T07 original task and physical scores did not replay")
    run.write(run.AUDIT, dict(exact=True, paths=paths, groups=groups, windows=len(rows),
                              folds=len(prediction["folds"]), verifier=run.digest(Path(__file__))))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=5)
    verify(cli.parse_args().workers)
