"""Replay locked per-task experts and test paired task gains across sequence groups."""

from collections import defaultdict
import gzip
import json
from pathlib import Path

import joblib
import numpy as np

from prism.atom_data import TASKS
from scripts import run_atom_alignment as ex
from scripts.analyze_atom_alignment import bootstrap_ci, sign_flip
from scripts.audit_atom_pair_specialist import features as pair_features
from scripts.lock_regime_specialists import ARCHIVED, CONFIRMATION, DEST, GENERIC
from scripts.refine_atom_alignment import static_metadata
from scripts.train_relational_specialists import features as geometry_features
from scripts.train_regime_rollout import RESULT


def paired_tasks(identities, prediction, comparator, *, draws_seed):
    """Input rows are already matched on case and at the same exact physical lead."""
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    targets = defaultdict(set)
    cluster_by_protein = {}
    for row, candidate, expert in zip(identities, prediction, comparator, strict=True):
        protein, cluster, task, target = row
        if cluster_by_protein.setdefault(protein, cluster) != cluster:
            raise ValueError(f"Inconsistent sequence group for {protein}")
        if not np.isfinite([candidate, expert, target]).all():
            raise ValueError("Nonfinite paired evaluation")
        grouped[task][cluster][protein].append([candidate, expert])
        targets[task].add(target)
    if set(grouped) != set(range(len(TASKS))):
        raise ValueError("Evaluation must cover every registered task")
    tests = {}
    for q, clusters in grouped.items():
        by_cluster = np.stack([np.mean([np.mean(cases, axis=0) for cases in proteins.values()], axis=0)
                               for proteins in clusters.values()])
        diff = by_cluster[:, 1] - by_cluster[:, 0]
        candidate, expert = by_cluster.mean(0)
        valid = len(diff) > 1 and len(targets[q]) > 1
        p = sign_flip(diff, draws_seed + q)[0] if valid else 1.
        tests[TASKS[q]] = dict(gain=float(diff.mean()), contender=float(candidate), comparator=float(expert),
                              ci95=bootstrap_ci(diff, draws_seed + q) if len(diff)>1 else None,
                              one_sided_p=float(p), clusters=len(diff))
    previous=0.
    for i, item in enumerate(sorted(tests.values(), key=lambda r:r["one_sided_p"])):
        previous = max(previous, min(1., (len(tests) - i) * item["one_sided_p"]))
        item["holm"] = previous
        item["win"] = item["gain"] > 0 and previous < .05
    return tests


def load_lock():
    lock = json.loads((DEST/"lock.json").read_text())
    if lock["fresh_split_sha256"] != ex.sha(CONFIRMATION) or lock["dev_split_sha256"] != ex.sha(ex.MANIFEST):
        raise ValueError("Locked comparator data protocol changed")
    if any(ex.sha(Path(name)) != expected for name, expected in lock["checkpoints"].items()):
        raise ValueError("Locked comparator changed")
    return lock


def predict_specialists(rows, lock):
    standard = joblib.load(ARCHIVED)
    geometric = joblib.load(GENERIC)
    pair = joblib.load(DEST/"two_ca.joblib")
    static_metadata(rows)
    scores = np.full(len(rows), np.nan)
    for task,group in enumerate(ex.training_set_index(rows)):
        reg = lock["task_comparators"][TASKS[task]]
        if reg["task"] != task:
            raise ValueError("Unexpected task in the comparator registry")
        if not len(group):
            continue
        subset = [rows[i] for i in group]
        selected = reg["winner"]
        if selected in ("direct","observable"):
            scores[group] = ex.baseline_predict(subset, standard, selected)[0]
            continue
        if selected == "two_ca":
            samples = pair.predict_proba(pair_features(subset))[:, 1, None]
        elif selected == "specialist":
            observed = np.stack([geometry_features(row) for row in subset])
            if task in ex.CONT:
                samples = np.stack([m.predict(observed) for m in geometric[task]],axis=1)
            else:
                samples = geometric[task][0].predict_proba(observed)[:,1,None]
        else:
            raise ValueError(f"Unknown specialist {selected}")
        scores[group] = ex.score(samples,np.asarray([r[3] for r in subset]),np.full(len(subset),task))
    if not np.isfinite(scores).all():
        raise ValueError("Each row requires a finite locked baseline score")
    return scores


def main():
    """Verify exact expert replay using development data, without reading confirmation."""
    lock = load_lock()
    rows = ex.cases(ex.read("validation",[ex.CFG["validation_replica"]]))
    scores = predict_specialists(rows, lock)
    tasks=defaultdict(lambda:defaultdict(list))
    output=RESULT/"locked_specialists_dev.jsonl.gz"
    with gzip.open(output,"wt") as stream:
        for (tr,q,t,y), score in zip(rows,scores,strict=True):
            tasks[q.task][tr.protein].append(float(score))
            stream.write(json.dumps(dict(protein=tr.protein,replica=tr.replica,temp=tr.temp,origin=t,
                              task=q.task,query=q.key,target=y,score=float(score)))+"\n")
    actual={TASKS[q]:float(np.mean([np.mean(v) for v in group.values()])) for q,group in tasks.items()}
    for name, value in actual.items():
        assert abs(value - lock["task_comparators"][name]["dev_score"]) < 1e-9, name
    ex.save(RESULT/"locked_specialists_dev.json",dict(scores=actual,rows=len(rows),
            sha256=ex.sha(output),lock=ex.sha(DEST/"lock.json")))
    print(actual)


if __name__=="__main__":
    main()
