"""Recompute hindsight and leave-one-draw-out scores by direct Python enumeration."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from scripts import v2_audit_atlas_candidate_potential as study


def enumerate_winners(bank):
    means = [sum(row)/3 for row in bank]
    best = min(means)
    winners = [j for j,u in enumerate(means) if u <= best+study.TOLERANCE]
    held_winners, held_scores = [], []
    for held in range(3):
        losses = [sum(x for s,x in enumerate(candidate) if s!=held)/2 for candidate in bank]
        choices = [i for i,value in enumerate(losses) if value <= min(losses)+study.TOLERANCE]
        held_winners.append(choices)
        held_scores.append(sum(bank[j][held] for j in choices)/len(choices))
    return winners, best, held_winners, held_scores


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    args = parser.parse_args()
    paths = {k:args.run.with_suffix(ext) for k,ext in (("config",".config.json"),("summary",".summary.json"),("raw",".raw.json.gz"))}
    raw, _ = study.archive.checked_run(study.SOURCE)
    summary = json.loads(paths["summary"].read_bytes())
    cfg = json.loads(paths["config"].read_bytes())
    if (summary["failures"] or summary["raw_sha256"] != study.coverage._digest(paths["raw"])
            or summary["config_sha256"] != study.coverage._digest(paths["config"])
            or any(study.coverage._digest(Path(p)) != h for p,h in cfg["parents"].items())):
        raise ValueError("parent or diagnostic archive fingerprints differ")
    estim = study.archive.read_raw(paths["raw"])
    indexed = {study.controls._window_key(row):row for row in estim["training"]+estim["development"]}
    inventory = [(r,bank) for block in raw["training"] for r,bank in zip(block["identities"],block["candidate_scores_seeded"],strict=True)]
    inventory.extend((r,r["candidate_scores"]) for r in raw["rows"])
    if len(indexed) != len(inventory):
        raise ValueError("unexpected diagnosis window inventory")
    max_delta, checks = 0., Counter()
    by_outcome = defaultdict(Counter)
    for source, bank in inventory:
        row = indexed.pop(study.controls._window_key(source))
        full, expected, held, prediction = enumerate_winners(bank)
        if full!=row["full_winners"] or held!=row["held_winners"]:
            raise ValueError("direct tied-set enumeration selected different physical candidates")
        differences = [abs(row["scores"]["oracle_all"]-expected), abs(row["scores"]["oracle_held"]-sum(prediction)/3),
                       *(abs(x-y) for x,y in zip(prediction,row["oracle_held_seeded"],strict=True))]
        max_delta = max(max_delta,*differences)
        checks["windows"] += 1
        checks["seed_selections"] += 3
        checks["seed_scores"] += len(differences)
        outcome = ("path" if source["family"]=="T02" else "positive" if source["event_lead"] is not None else "censored")
        c = by_outcome[source["track"],source["family"],outcome]
        c["n"] += 1
        c["unique"] += len(full)==1
        c["all_routes_tied"] += len(full)==len(bank)
        c["stop_among_best"] += 0 in full
        c["same_single_winner_all_three_seeds"] += all(len(s)==1 and s==full for s in row["single_seed_winners"]) and len(full)==1
    if indexed or max_delta>1e-12:
        raise ValueError("independent oracle score verification failed")
    subset_changes = {}
    for role, panels in summary["panels"].items():
        for family, panel in panels.items():
            names = panel["column_order"]
            values = np.asarray(list(panel["cluster_means"].values()))
            rng = np.random.default_rng(study.controls.BOOTSTRAP_SEED)
            draws = rng.integers(len(values),size=(study.BOOTSTRAPS,len(values)))
            deltas = {}
            for oracle in study.ORACLES:
                for smaller in study.SIZES:
                    effect = values[:,names.index("subset/all/"+oracle)] - values[:,names.index(f"subset/{smaller}/{oracle}")]
                    deltas[f"{oracle}_all_minus_{smaller}"] = dict(mean=float(effect.mean()),
                        ci95=np.quantile(effect[draws].mean(axis=1), [.025,.975]).tolist())
            subset_changes.setdefault(role,{})[family]=deltas
    out = dict(config_sha256=summary["config_sha256"],summary_sha256=study.coverage._digest(paths["summary"]),
        source_sha256=study.coverage._digest(Path(__file__)), max_delta=max_delta, checked=dict(checks),
        counts_by_outcome={":".join(k):dict(v) for k,v in by_outcome.items()}, paired_nested_bank_effect=subset_changes)
    study.coverage._write(args.run.with_suffix(".audit.json"),out)
    print(checks,max_delta)


if __name__ == "__main__":
    main()
