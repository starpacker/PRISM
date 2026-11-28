"""Check corrected task-swap scores against the independent native torsion benchmark."""

from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_task_coverage as coverage


def read_raw(path):
    with gzip.open(path, "rt") as packed:
        return json.load(packed)


def checked_run(prefix):
    path = prefix.with_suffix(".raw.json.gz")
    summary = json.loads(prefix.with_suffix(".summary.json").read_bytes())
    for field, suffix in (("raw", ".raw.json.gz"), ("fit", ".fit.json"), ("config", ".config.json"), ("replay", ".replay.json")):
        if summary[field + "_sha256"] != coverage._digest(prefix.with_suffix(suffix)):
            raise ValueError(f"inconsistent {field} for {prefix}")
    if summary["failures"]:
        raise ValueError(f"an experiment failed: {prefix}")
    return read_raw(path), summary


def indexed_banks(raw, train):
    indexed = {}
    if train:
        for block in raw["training"]:
            for window, bank in zip(block["identities"], block["candidate_scores_seeded"], strict=True):
                key = controls._window_key(window)
                if key in indexed:
                    raise ValueError("duplicate training utility identity")
                indexed[key] = (window["family"], block["fold"], block["candidates"], bank)
    else:
        for row in raw["rows"]:
            key = controls._window_key(row)
            if key in indexed:
                raise ValueError("duplicate evaluation identity")
            indexed[key] = (row["family"], row["trials"], row.get("event_lead"), row["candidate_scores"])
    return indexed


def check_changes(before, after, train):
    a, b = indexed_banks(before, train), indexed_banks(after, train)
    if a.keys() != b.keys():
        raise ValueError("the corrected run does not have identical window keys")
    windows, scalars, changed = Counter(), Counter(), Counter()
    for key, (family, membership, identity, bank) in a.items():
        f, m, i, current = b[key]
        if (f, m, i) != (family, membership, identity):
            raise ValueError("fold/schedule/label changed across correction")
        bank, current = np.asarray(bank), np.asarray(current)
        if bank.shape != current.shape:
            raise ValueError("candidate bank or seed count changed")
        windows[family] += 1
        scalars[family] += current.size
        changed[family] += int(np.count_nonzero(bank != current))
    if changed["T02"] == 0 or changed["T04"] or changed["T11"]:
        raise ValueError(f"unexpected physical scope of score changes: {changed}")
    return dict(windows=dict(windows), candidate_seed_scores=dict(scalars), changed_candidate_seed_scores=dict(changed))


def check_controls(raw, comparison):
    selected = [r for r in comparison if r["matched"] and r["track"] != "train"]
    expected = {controls._window_key(r): r for r in selected}
    angular = [r for r in raw["rows"] if r["family"] == "T02"]
    if len(expected) != len(selected) or {controls._window_key(r) for r in angular} != expected.keys():
        raise ValueError("separate T02 fit and joint protocol do not cover exactly the same common windows")
    max_persistence = max_var = 0.
    counts = Counter()
    for row in angular:
        other = expected[controls._window_key(row)]
        if row["kind"] != other["kind"]:
            raise ValueError("phi/psi assignment differs from the independent corrected comparison")
        max_persistence = max(max_persistence, abs(row["scores"]["persistence"] - other["scores"]["persistence"]))
        v, w = np.asarray(row["seeded"]["target_history_var"]), np.asarray(other["common_var_seeded"])
        if v.shape != w.shape or v.shape != (3,):
            raise ValueError("changed stochastic comparison budget")
        max_var = max(max_var, float(np.abs(v - w).max()))
        counts[row["track"]] += 1
    if max_persistence > 1e-12 or max_var > 1e-10:
        raise ValueError(f"corrected native control mismatch {max_persistence=} {max_var=}")
    return dict(windows=dict(counts), persistence_scores=len(angular), var21_seed_scores=3*len(angular),
                max_persistence_delta=max_persistence, max_var_delta=max_var)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("warm", "rolling", "reference", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    base = Path("results/benchmark")
    refs = read_raw(args.reference.with_suffix(".raw.json.gz"))["rows"]
    ref_summary = json.loads(args.reference.with_suffix(".summary.json").read_bytes())
    if (ref_summary["failures"] or ref_summary["raw_sha256"] != coverage._digest(args.reference.with_suffix(".raw.json.gz"))):
        raise ValueError("separate torsion evaluation archive changed")
    checks, parents = {}, {}
    for stage, old, new in (("warm", base/"atlas_multitask_context_v1", args.warm),
                             ("rolling", base/"atlas_multitask_rolling_v1", args.rolling)):
        raw, _ = checked_run(new)
        prior, _ = checked_run(old)
        if prior["layouts"] != raw["layouts"]:
            raise ValueError("correcting the torsion changed a static query binding, program or candidate")
        checks[stage] = dict(folds=check_changes(prior, raw, True), development=check_changes(prior, raw, False),
                             separate_t02_reference=check_controls(raw, refs))
        for prefix in (new, old, args.reference):
            path = prefix.with_suffix(".summary.json")
            parents[str(path)] = coverage._digest(path)
    coverage._write(args.out, dict(parents=parents, audits=checks, code_sha256=coverage._digest(Path(__file__))))
    print(checks)


if __name__ == "__main__":
    main()
