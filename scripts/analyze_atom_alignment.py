"""Summarize matched atom-alignment forecasts and test gains by sequence cluster."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
from itertools import groupby
import json
import math
from operator import itemgetter
from pathlib import Path
import sqlite3
import tempfile

import numpy as np

from prism.atom_data import TASKS as TASK_NAMES


BASELINES = ("persistence", "observable", "direct", "wide", "universal", "markov")
TASKS = tuple(map(str, range(len(TASK_NAMES))))
EVENTS = {"3", "5", "6", "7", "8", "9"}
PRIMARY = "unseen_protein"
FOLDS = (PRIMARY, "replica", "unseen_query")
CASE = ("fold", "task", "cluster", "protein", "replica", "temp", "time", "query")
KEY = (*CASE, "seed", "method")
COLUMNS = (*KEY, "score", "target")
BOOTSTRAP_DRAWS = 10000
SIGN_DRAWS = 99999
EXACT_LIMIT = 16
SEED = 20261126


def load_scores(db, path):
    """Disk-backed ordering bounds memory and checks uniqueness regardless of CSV order."""
    key = ",".join(KEY)
    db.execute(f"CREATE TABLE scores ({key}, score REAL, target REAL, "
               f"PRIMARY KEY ({key})) WITHOUT ROWID")
    protein_clusters = {}
    count = 0
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        if len(header) != len(set(header)) or any(k not in header for k in COLUMNS):
            raise ValueError(f"invalid scores header {header}")
        project = itemgetter(*(header.index(k) for k in COLUMNS))

        def records():
            nonlocal count
            for row in reader:
                if len(row) != len(header):
                    raise ValueError(f"invalid row length on line {reader.line_num}")
                *identifiers, score_text, target_text = project(row)
                fold, task, cluster, protein = identifiers[:4]
                if task not in TASKS or not all(identifiers):
                    raise ValueError(f"missing key or unknown task on line {reader.line_num}")
                if protein_clusters.setdefault(protein, cluster) != cluster:
                    raise ValueError(f"inconsistent sequence cluster for {protein}")
                target = float(target_text)
                if not math.isfinite(target) or (task in EVENTS and target not in (0, 1)):
                    raise ValueError(f"invalid target on line {reader.line_num}")
                score = float(score_text) if score_text else math.nan
                if math.isfinite(score) and (score < 0 or (task in EVENTS and score > 1)):
                    raise ValueError(f"score outside metric range on line {reader.line_num}")
                count += 1
                yield (*identifiers, score if math.isfinite(score) else None, target)

        placeholders = ",".join("?" for _ in COLUMNS)
        try:
            db.executemany(f"INSERT INTO scores VALUES ({placeholders})", records())
        except sqlite3.IntegrityError as error:
            raise ValueError(f"duplicate score key at CSV line {reader.line_num}") from error
    if not count:
        raise ValueError("empty score table")
    return count


def sign_flip(values, seed):
    """Inclusive right tail under independent, symmetric cluster-level differences."""
    values = np.asarray(values, dtype=float)
    values = values[values != 0]
    n = len(values)
    cutoff = values.sum() - 16 * np.finfo(float).eps * np.abs(values).sum()
    exact = n <= EXACT_LIMIT
    draws = 2**n if exact else SIGN_DRAWS
    rng = np.random.default_rng(seed)
    hits = 0
    for start in range(0, draws, 512):
        size = min(draws - start, 512)
        if exact:
            bits = (np.arange(start, start + size)[:, None] >> np.arange(n)) & 1
        else:
            bits = rng.integers(0, 2, size=(size, n), dtype=np.int8)
        sums = ((2 * bits - 1) * values).sum(axis=1)
        hits += int(np.count_nonzero(sums >= cutoff))
    p = hits / draws if exact else (hits + 1) / (draws + 1)
    return p, "exact" if exact else "monte_carlo", draws


def bootstrap_ci(values, seed):
    """Percentile interval for the unweighted mean of independent cluster effects."""
    rng = np.random.default_rng(seed)
    means = np.empty(BOOTSTRAP_DRAWS)
    for start in range(0, len(means), 512):
        batch = means[start:start + 512]
        batch[:] = rng.choice(values, size=(len(batch), len(values))).mean(axis=1)
    return np.quantile(means, [.025, .975]).tolist()


class MethodScores:
    def __init__(self):
        self.rows = 0
        self.finite = 0
        self.cases = 0
        self.by_protein = defaultdict(lambda: [0.0, 0])

    def add(self, cluster, protein, scores):
        self.rows += len(scores)
        values = [v for v in scores.values() if v is not None]
        self.finite += len(values)
        if values:
            self.cases += 1
            accumulator = self.by_protein[cluster, protein]
            accumulator[0] += math.fsum(values) / len(values)
            accumulator[1] += 1

    def summary(self):
        proteins = defaultdict(list)
        for (cluster, _), (total, count) in self.by_protein.items():
            proteins[cluster].append(total / count)
        cluster_scores = {c: math.fsum(v) / len(v) for c, v in proteins.items()}
        return {
            "score": float(np.mean(list(cluster_scores.values()))) if cluster_scores else None,
            "rows": self.rows, "failed_rows": self.rows - self.finite, "cases_scored": self.cases,
            "proteins_scored": len(self.by_protein), "cluster_scores": cluster_scores,
        }


def compare(main, other, pairs, expected, constant_target, seed):
    result = {"status": "method_missing", "paired_rows": pairs, "gain": None,
              "gain_ci95": None, "p_one_sided": None, "p_holm": None}
    if not main["rows"] or not other["rows"]:
        return result
    if pairs != expected:
        result["status"] = "incomplete_pairs"
        return result
    effects = {c: value - main["cluster_scores"][c] for c, value in other["cluster_scores"].items()}
    values = np.array(list(effects.values()))
    result.update(cluster_gains=effects, gain=float(values.mean()))
    if len(values) < 2:
        result["status"] = "insufficient_clusters"
        return result
    result["gain_ci95"] = bootstrap_ci(values, seed)
    if constant_target:
        result["status"] = "constant_target"
    elif np.ptp(values) <= 16 * np.finfo(float).eps * np.max(np.abs(values)):
        result["status"] = "constant_cluster_gain"
    else:
        p, algorithm, draws = sign_flip(values, seed)
        result.update(status="tested", p_one_sided=p, sign_flip_mode=algorithm, sign_flip_draws=draws)
    return result


def summarize_block(task, rows, seed):
    scores = defaultdict(MethodScores)
    proteins, clusters, event_clusters = set(), set(), set()
    pair_counts = Counter()
    cases = seed_cases = events = 0
    minimum, maximum = math.inf, -math.inf
    for case, group in groupby(rows, key=lambda row: row[:len(CASE)]):
        _, _, cluster, protein, *_ = case
        by_method = defaultdict(dict)
        seeds = set()
        target = None
        for row in group:
            fit_seed, method, score, value = row[-4:]
            if target is not None and value != target:
                raise ValueError(f"inconsistent target across methods or seeds for case {case}")
            target = value
            seeds.add(fit_seed)
            by_method[method][fit_seed] = score
        cases += 1
        seed_cases += len(seeds)
        proteins.add(protein)
        clusters.add(cluster)
        minimum, maximum = min(minimum, target), max(maximum, target)
        if task in EVENTS and target == 1:
            events += 1
            event_clusters.add(cluster)
        main = by_method.get("aligned", {})
        for method, estimates in by_method.items():
            scores[method].add(cluster, protein, estimates)
            if method != "aligned":
                pair_counts[method] += sum(v is not None and main.get(s) is not None
                                           for s, v in estimates.items())
    methods = {m: scores[m].summary() for m in sorted(set(scores) | set(BASELINES) | {"aligned"})}
    comparisons = {m: compare(methods["aligned"], v, pair_counts[m], seed_cases,
                              minimum == maximum, seed)
                   for m, v in methods.items() if m != "aligned"}
    eligible = [m for m in BASELINES if comparisons[m]["gain"] is not None]
    return {
        "task_name": TASK_NAMES[int(task)], "status": "scored" if cases else "no_rows",
        "metric": "Brier" if task in EVENTS else "CRPS",
        "clusters": len(clusters), "proteins": len(proteins), "cases": cases, "seed_cases": seed_cases,
        "target_range": [minimum, maximum] if cases else None,
        "events": events if task in EVENTS else None,
        "event_clusters": len(event_clusters) if task in EVENTS else None,
        "methods": methods, "comparisons": comparisons,
        "strongest_baseline": min(eligible, key=lambda m: methods[m]["score"]) if eligible else None,
    }


def apply_holm(blocks):
    """Keep the predeclared family intact by reserving all unavailable tests at p=1."""
    tests = [blocks[task]["comparisons"][m] for task in TASKS for m in BASELINES]
    def sort_key(test):
        return 1.0 if test["p_one_sided"] is None else test["p_one_sided"]

    maximum = 0.
    for rank, test in enumerate(sorted(tests, key=sort_key)):
        maximum = max(maximum, min(1., (len(tests) - rank) * sort_key(test)))
        if test["p_one_sided"] is not None:
            test["p_holm"] = maximum
    for block in blocks.values():
        planned = [block["comparisons"][m] for m in BASELINES]
        block["beats_all_baselines_holm_0.05"] = all(
            r["p_holm"] is not None and r["p_holm"] < .05 and r["gain"] > 0 for r in planned)


def analyze(path, seed=SEED):
    path = Path(path)
    folds = defaultdict(dict)
    with tempfile.TemporaryDirectory() as temp:
        db = sqlite3.connect(Path(temp) / "scores.sqlite")
        try:
            db.execute("PRAGMA journal_mode=OFF")
            count = load_scores(db, path)
            ordered = db.execute(f"SELECT * FROM scores ORDER BY {','.join(KEY)}")
            for (fold, task), group in groupby(ordered, key=itemgetter(0, 1)):
                folds[fold][task] = summarize_block(task, group, seed)
        finally:
            db.close()
    for fold in sorted(set(FOLDS) | set(folds)):
        for task in TASKS:
            if task not in folds[fold]:
                folds[fold][task] = summarize_block(task, (), seed)
    apply_holm(folds[PRIMARY])
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "input": {"path": str(path), "sha256": digest, "score_rows": count},
        "protocol": {"analysis_seed": seed, "unit": "sequence cluster", "baseline_names": BASELINES,
                     "averaging_order": ["fit seeds per case", "cases per protein",
                                         "proteins per sequence cluster", "sequence clusters"],
                     "case_key": CASE, "gain": "baseline score minus aligned score",
                     "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_interval": "pointwise percentile 95%",
                     "test": "one-sided paired sign flip of cluster mean gains",
                     "null_assumption": "independent clusters with sign-symmetric cluster effects under the null",
                     "exact_nonzero_clusters_limit": EXACT_LIMIT, "monte_carlo_draws": SIGN_DRAWS,
                     "holm_fold": PRIMARY, "holm_family_size": len(TASKS) * len(BASELINES),
                     "holm_alpha": .05, "numpy_version": np.__version__},
        "folds": dict(folds),
    }


def format_number(v):
    return "—" if v is None else f"{v:.5g}"


def markdown(summary):
    lines = [
        "# Atom-alignment rollout scores", "",
        "CRPS scores continuous outcomes and Brier score measures binary events. "
        "Lower scores indicate better forecasts. Positive gains favor aligned rollouts. "
        "Each case averages training seeds. Cases receive equal weight within a protein, "
        "proteins receive equal weight within a sequence cluster, and clusters receive equal weight.", "",
        "The table identifies the lowest-scoring fully paired baseline in each evaluation sample. "
        "Its pointwise 95% cluster-bootstrap interval is descriptive after ranking the baselines. "
        "The one-sided sign-flip test assumes independent clusters with sign-symmetric paired "
        "effects under the null. Holm adjustment covers the 60 planned unseen-protein tests. "
        "Unscored, incomplete and untestable comparisons reserve their place in that family. "
        "Other folds and intervention controls are exploratory.", "",
        "Case counts remove duplicate seeds and methods. Each event count gives positive cases. "
        "All method scores, paired support counts, cluster effects, raw and adjusted P values, "
        "and reasons for abstention appear in [summary.json](summary.json).",
    ]
    for fold, tasks in summary["folds"].items():
        lines.extend(["", f"## {fold}", ""])
        if all(block["status"] == "no_rows" for block in tasks.values()):
            lines.append("No score rows were supplied for this protocol.")
            continue
        lines.extend(["| Task | Metric | Clusters | Cases | Events | Aligned | Strongest paired baseline | Baseline score | Gain [95% CI] | Holm P | Inference |",
                      "|---|---|---:|---:|---:|---:|---|---:|---|---:|---|"])
        for task in TASKS:
            block = tasks[task]
            strongest = block["strongest_baseline"]
            methods = block["methods"]
            baseline = methods.get(strongest, {}).get("score")
            comparison = block["comparisons"].get(strongest, {})
            ci = comparison.get("gain_ci95")
            gain = format_number(comparison.get("gain"))
            if ci is not None:
                gain += f" [{format_number(ci[0])}, {format_number(ci[1])}]"
            status = comparison.get("status", "no complete comparison" if block["cases"] else "no rows")
            entries = [f"{task} {block['task_name']}", block["metric"], block["clusters"], block["cases"], format_number(block["events"]),
                       format_number(methods["aligned"]["score"]), strongest or "—", format_number(baseline),
                       gain, format_number(comparison.get("p_holm")), status]
            lines.append("| " + " | ".join(map(str, entries)) + " |")
    if not any("compos" in fold.lower() for fold in summary["folds"]):
        lines.extend(["", "No independently scored composition fold was supplied."])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=Path("results/atom_alignment/scores.csv.gz"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/atom_alignment"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    summary = analyze(args.scores, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (args.output_dir / "analysis.md").write_text(markdown(summary))


if __name__ == "__main__":
    main()
