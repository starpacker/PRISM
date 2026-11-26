"""Select and lock the strongest legally matched independent expert per task."""

from collections import defaultdict
import gzip
import json
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from prism.atom_data import TASKS
from scripts import run_atom_alignment as ex
from scripts.audit_atom_pair_specialist import features as pair_features


DEST = Path("artifacts/regime_specialist_lock")
CONFIRMATION = Path("data/splits/relational_confirmation.json")
PUBLIC = Path("results/relational_rollout")
GENERIC = Path("artifacts/relational_specialists/specialists.joblib")
ARCHIVED = Path("artifacts/atom_alignment/baselines.joblib")
PAIR_REFERENCE = Path("results/atom_alignment/pair_specialist_scores.jsonl.gz")
# For the omitted tasks, the old observable control incorporates MD trajectory
# frame zero. That frame is outside the input at origins 36 and 68 ns.
OBSERVABLE_ALLOWED = {4, 5, 7, 8, 9}


def options(task, scores):
    result = {"specialist": scores["specialist"][str(task)],
              "direct": scores["direct"][str(task)]}
    if task in OBSERVABLE_ALLOWED:
        result["observable"] = scores["observable"][str(task)]
    if task == 5:
        result["two_ca"] = scores["two_ca"]
    return result


def protein_mean(rows, scores):
    groups = defaultdict(list)
    for (tr, _, _, _), score in zip(rows, scores, strict=True):
        groups[tr.protein].append(float(score))
    return float(np.mean([np.mean(v) for v in groups.values()]))


def fit_two_ca():
    start = time.monotonic()
    train = [row for row in ex.cases(ex.read("train", ex.CFG["train_replicas"]), True)
             if row[1].task == 5]
    config = json.loads((PAIR_REFERENCE.parent/"pair_specialist.json").read_text())
    if config["split_sha256"] != ex.sha(ex.MANIFEST) or config["raw_sha256"] != ex.sha(PAIR_REFERENCE):
        raise ValueError("Earlier pair fit used a different split or output")
    model = HistGradientBoostingClassifier(**config["model_options"])
    model.fit(pair_features(train), np.asarray([row[3] for row in train]))
    fitting = time.monotonic() - start
    dev = [row for row in ex.cases(ex.read("validation", [ex.CFG["validation_replica"]])) if row[1].task == 5]
    prob = model.predict_proba(pair_features(dev))[:, 1]
    score = protein_mean(dev, (prob - np.array([r[3] for r in dev]))**2)
    historical = defaultdict(list)
    with gzip.open(PAIR_REFERENCE, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if row["task"] == 5 and row["fold"] == "validation":
                historical[row["protein"]].append(row["score"])
    expected = np.mean([np.mean(v) for v in historical.values()])
    if not np.isclose(score, expected, rtol=0, atol=1e-9):
        raise ValueError("Two-C-alpha objective failed to reproduce its prior development score")
    artifact = DEST / "two_ca.joblib"
    joblib.dump(model, artifact)
    return artifact, score, dict(rows=len(train), fit_including_load_seconds=fitting)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    pair, score, pair_fit = fit_two_ca()
    geometrical = json.loads((PUBLIC/"specialists.json").read_text())
    archived = json.loads((PUBLIC/"archived_baselines_validation.json").read_text())
    if geometrical["checkpoint_sha256"] != ex.sha(GENERIC):
        raise ValueError("Specialists checkpoint disagrees with the development report")
    if archived["train_split"] != ex.sha(ex.MANIFEST):
        raise ValueError("Archived comparison used a different development split")
    scores = {**archived["score"], "specialist": geometrical["scores"], "two_ca":score}
    selected = {}
    for index, name in enumerate(TASKS):
        pool = options(index, scores)
        winner = min(sorted(pool), key=pool.get)
        selected[name] = dict(task=index, winner=winner, dev_score=pool[winner],
                              dev_candidates=pool, metric="CRPS" if index in ex.CONT else "Brier")
    files = [pair, GENERIC, ARCHIVED]
    ex.save(DEST/"lock.json", dict(scope="primary independent, legal-history specialists within the registered pool",
        dev_split_sha256=ex.sha(ex.MANIFEST), fresh_split_sha256=ex.sha(CONFIRMATION),
        history_ns=2,horizon_ns=16,select="minimum per-protein mean development score, lexicographic tie break",
        task_comparators=selected, checkpoints={str(f):ex.sha(f) for f in files}, pair_fit=pair_fit,
        extra_history_controls=["radius","native_contact","block_distance","instability","network_loss"],
        inference_info="task, three observed frames, declared static reference, temperature and origin; "
                       "deterministic observable computations from these inputs allowed"))
    print({k:(v["winner"],round(v["dev_score"],6)) for k,v in selected.items()})


if __name__=="__main__":
    main()
