"""Retrospective gain and region gates on the 120 ATLAS R1 training clusters, from stored per-window scores."""

import gzip
import json
from pathlib import Path

import numpy as np

from prism.v3 import task_admission as ta

BASE = Path("results/benchmark/atlas_v3_auxiliary_opportunity_v2")
OUT = Path("results/v3/task_admission_v1/auxiliary_opportunity_retro.json")
# Brier-type tasks share the contract's absolute margin scale. Distance (nm) and circular energy do not.
SCALE = dict(T01="nm CRPS", T02="circular energy", T03="Brier", T04="Brier", T11="Brier")


def cluster_values(records, family, arm):
    out, events = {}, {}
    for record in records:
        per_task = []
        for row in record["rows"]:
            if row["family"] != family or row["status"] != "selected":
                continue
            values = np.asarray(row["scores"][arm], dtype=float)
            if np.isfinite(values).any():
                per_task.append(np.nanmean(values))
                events[record["cluster"]] = events.get(record["cluster"], 0) + int(row["events"])
        if per_task:
            out[record["cluster"]] = float(np.mean(per_task))
    return out, events


def main():
    contract = ta.Contract()
    records = json.load(gzip.open(BASE / "scores.json.gz"))["records"]
    result = {}
    for family in SCALE:
        arms = {a: cluster_values(records, family, a) for a in ("H3", "H5", "BUNDLE", "REPLACE")}
        names = sorted(set.intersection(*(set(v[0]) for v in arms.values())))
        group = np.asarray(names)
        pick = lambda a: np.asarray([arms[a][0][n] for n in names])
        events = arms["H5"][1]
        coverage = dict(clusters=len(names), event_clusters=sum(events.get(n, 0) > 0 for n in names)
                        if family in ("T03", "T04", "T11") else len(names))
        gain = ta.gate_gain(pick("H5"), pick("BUNDLE"), group, contract)
        harder = ta.gate_gain(pick("H3"), pick("BUNDLE"), group, contract)
        region = ta.gate_region(pick("REPLACE"), pick("BUNDLE"), group, contract)
        status = ta.decide(coverage, dict(contract=contract, budget=None, gap=None, gain=gain,
                                          region=region, retention=None))
        result[family] = dict(scale=SCALE[family], coverage=coverage, mean_H5=float(pick("H5").mean()),
                              mean_BUNDLE=float(pick("BUNDLE").mean()), gain_vs_H5=gain, gain_vs_H3_sensitivity=harder,
                              region=region, status=list(status),
                              unit_note=None if SCALE[family] == "Brier" else
                              "margin 0.01 is an absolute value in this unit; the registered audit used a 5% relative effect")
    OUT.write_text(json.dumps(dict(
        retrospective=True, contract_digest=contract.digest(), source=str(BASE),
        controls="gain: H5 (40 B target history) minus BUNDLE (40 B). Sensitivity against H3, the shorter target layout. "
                 "Region: same-operator disjoint-region REPLACE minus BUNDLE.",
        caveat="The summary report was read before this pass, so it is not outcome-blind. Budget, gap and retention not run.",
        families=result), indent=2) + "\n")
    for family, r in result.items():
        print(family, r["coverage"], "gain %+.4f [%+.4f, %+.4f]" % (r["gain_vs_H5"]["mean"], r["gain_vs_H5"]["low"], r["gain_vs_H5"]["high"]),
              "H3 %+.4f" % r["gain_vs_H3_sensitivity"]["mean"],
              "region %+.4f [%+.4f, %+.4f]" % (r["region"]["mean"], r["region"]["low"], r["region"]["high"]), r["status"][0])


if __name__ == "__main__":
    main()
