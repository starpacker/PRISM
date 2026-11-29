"""Replay native T07 directional inputs, sealed models and JSON score rows."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from scripts import v3_screen_t07_oriented_contacts as run


def verify(workers):
    cfg, _, cases = run.registered()
    run.COMMITTED(run.SUMMARY, run.RAW)
    forecast = run.sealed()
    inputs = run.READZ(run.PREFIX)["records"]
    stored = {r["cluster"]: r for r in inputs}
    original = {r["cluster"]: r for r in run.READZ(run.prior.PREFIX)["records"]}
    projection = run.base.prior.parallel(run.extract_case, ((c, original[c["cluster"]]) for c in cases), workers)
    for fresh in projection:
        expected = stored.pop(fresh["cluster"])
        if any(expected[k] != v for k, v in fresh.items() if k != "worker_s"):
            raise ValueError("original T07 physical atom binding or prefix did not replay")
    if stored:
        raise ValueError("native prefix replay lost sequence/source groups")

    tables = {t: run.table(inputs, t) for t in cfg["temperatures"]}
    probabilities = 0
    for fold in forecast["folds"]:
        ids, valid, predictors = tables[fold["temp"]]
        ix = np.asarray([i for i, k in enumerate(ids) if cfg["sequence_folds"][k[0]] == fold["fold"]])
        if [list(ids[i]) for i in ix] != fold["ids"] or valid[ix].tolist() != fold["available"]:
            raise ValueError("T07 exact score IDs or available windows changed")
        models = joblib.load(fold["model"])
        p = {a: model.predict_proba(predictors[a][ix])[:, 1] for a, model in models.items()}
        p["target_tuned"] = p[fold["target_choice"]]
        p["swap_intervention"] = models["orientation"].predict_proba(predictors["swap"][ix])[:, 1]
        for a in (*run.MATCHED, "swap_intervention"):
            p[a] = np.where(valid[ix], p[a], p["target_tuned"])
        if any(not np.array_equal(v, fold["probabilities"][a]) for a, v in p.items()):
            raise ValueError("native T07 oriented-contact probabilities changed")
        probabilities += len(ix) * len(p)

    rows, parity = run.scored(forecast)
    normalized = [dict(r, key=list(r["key"])) for r in rows]
    summary = run.READ(run.SUMMARY)
    if (normalized != run.READZ(run.RAW) or run.summarize(cfg, rows) != summary["tracks"]
            or parity != summary["plain_max_error"]):
        raise ValueError("T07 score or H3 parity failed replay")
    run.WRITE(run.AUDIT, dict(exact=True, native_groups=len(projection), probabilities=probabilities,
                              windows=len(rows), baseline_max_error=parity,
                              verifier=run.DIGEST(Path(__file__))))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=16)
    verify(cli.parse_args().workers)
