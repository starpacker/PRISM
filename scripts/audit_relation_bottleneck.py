"""Summarize independent relation projections and replay packaged free trajectories."""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import torch

from prism.atom_data import TASKS
from prism.peptide_neighborhoods import STRUCTURE_TASKS
from scripts import run_atom_alignment as ex
from scripts.audit_contact_rollout_runtime import restore_bundle
from scripts.audit_edge_projection import encode
from scripts.evaluate_regime_secondary import REGISTRY, read_development
from scripts.refine_atom_alignment import static_metadata
from scripts.regime_confirmation import bootstrap_ci, load_lock, paired_tasks
from scripts.summarize_mixture_calibration import summarize
from scripts.summarize_regime_rollout import read
from scripts.train_mixture_calibration import evaluate
from scripts.train_relation_bottleneck import FORECASTS, PREVIOUS_RESULTS, RESULT, RUN


def read_protocol():
    protocol = json.loads((RUN/"protocol.json").read_text())
    lock = load_lock()
    if protocol["secondary_sha256"] != ex.sha(REGISTRY) or protocol["split_sha256"] != ex.sha(ex.MANIFEST):
        raise ValueError("Changed development registry")
    if protocol["sealed_sha256"] != lock["fresh_split_sha256"]:
        raise ValueError("Changed sealed confirmation registry")
    return protocol


def cohort_files():
    root = Path("results/regime_rollout")
    return {
        "primary": (ex.REG["folds"]["validation"], root/"locked_specialists_dev.jsonl.gz", "score"),
        "secondary": (json.loads(REGISTRY.read_text())["validation"],
                      root/"secondary_development/matched_scores.jsonl.gz", "comparator"),
    }


def forecasts(protocol):
    results = {}
    for cohort, (specs, path, field) in cohort_files().items():
        score = summarize(cohort, protocol, specs, path, field, result_dir=RESULT)
        reference = read(path)
        keys = sorted(reference)
        cluster = {r["system"]: r["cluster"] for r in specs}
        ids = [(k[0], cluster[k[0]], k[1], reference[k]["target"]) for k in keys]
        stack = {}
        for arm in FORECASTS:
            trials = []
            for seed in protocol["cfg"]["seeds"]:
                trial = RESULT/f"{cohort}_{arm}_{seed}.jsonl.gz"
                if arm == "source" and ex.sha(trial) != ex.sha(PREVIOUS_RESULTS/f"{cohort}_group_{seed}.jsonl.gz"):
                    raise ValueError("Frozen source output differed from the previous experiment")
                raw = read(trial)
                trials.append([raw[k]["score"] for k in keys])
            stack[arm] = np.mean(trials, axis=0)
        comparison = paired_tasks(ids, stack["relation32"], stack["physical32"], draws_seed=26122835)
        results[cohort] = dict(scores=score, relation_over_physical=comparison)
        print(cohort, {q: round(r["gain"], 5) for q,r in comparison.items()}, flush=True)
    ex.save(RESULT/"rollout_summary.json", dict(history_ns=2, horizon_ns=16, cohorts=results))


def probe_file(part, variant, seed):
    raw = RESULT/f"probe_{part}_{variant}_{seed}.jsonl.gz"
    if variant == "source":
        note = json.loads((RUN/f"source_probe_{seed}.json").read_text())["cohorts"][part]
    else:
        note = json.loads((RUN/f"{variant}_{seed}.json").read_text())["probe"]["cohorts"][part]
    if note["sha256"] != ex.sha(raw):
        raise ValueError("Changed probe output")
    scores = read(raw)
    if len(scores) != note["rows"]:
        raise ValueError("Probe coverage differs from its registration")
    return scores


def probes(protocol):
    arms = ("source", "physical32", *(f"relation{d}" for d in protocol["cfg"]["supervised_widths"]))
    evidence = {}
    for name, (specs, path, field) in cohort_files().items():
        baseline = read(path)
        cluster = {r["system"]: r["cluster"] for r in specs}
        by_arm = {arm: [probe_file(name,arm,s) for s in protocol["cfg"]["seeds"]] for arm in arms}
        expected = {k for k in baseline if k[1] in STRUCTURE_TASKS}
        for trials in by_arm.values():
            if any(x.keys() != expected or any(x[k]["target"] != baseline[k]["target"] for k in x) for x in trials):
                raise ValueError("Probe and locked scores differ in cases or outcomes")
        evidence[name] = {}
        for q in STRUCTURE_TASKS:
            by_protein = defaultdict(lambda: defaultdict(list))
            for k in sorted(expected):
                if k[1] == q:
                    values = [np.mean([trial[k]["score"] for trial in trial_list]) for trial_list in by_arm.values()]
                    by_protein[cluster[k[0]]][k[0]].append([baseline[k][field], *values])
            values = np.asarray([np.mean([np.mean(v,axis=0) for v in group.values()], axis=0)
                                 for group in by_protein.values()])
            results = {}
            for i, key in enumerate(arms, start=1):
                delta = 1 if key != "source" else 0
                gains = values[:, delta] - values[:, i]
                results[key] = dict(brier=float(values[:,i].mean()), paired_gain=float(gains.mean()),
                                    ci95=bootstrap_ci(gains, 26122955+q+i))
            evidence[name][TASKS[q]] = dict(specialist=float(values[:,0].mean()),
                groups=len(values), scores=results)
        print(name, {q: {k:round(g["brier"],4) for k,g in v["scores"].items()}
                     for q,v in evidence[name].items()}, flush=True)
    ex.save(RESULT/"probe_summary.json",dict(scope="direct diagnostic on frozen development cohorts",
        history_ns=2, horizon_ns=16, reference="frozen parent probe", cohorts=evidence))


def replay(protocol, history_only, *, calibrated=False):
    start = time.monotonic()
    cfg, study = protocol["cfg"], protocol["study"]
    spec = json.loads(REGISTRY.read_text())
    rows = ex.cases(read_development(spec))
    static_metadata(rows)
    root = RESULT/"adjusted" if calibrated else RESULT
    out = root/("memory" if history_only else "replay")
    out.mkdir(exist_ok=True)
    records = []
    by_model = defaultdict(list)
    arms = ("adjusted",) if calibrated else ("physical32","relation32")
    for seed in cfg["seeds"]:
        for arm in arms:
            init = time.monotonic()
            checkpoint = RUN/f"{arm}_{seed}.pt"
            net, stats = restore_bundle(checkpoint, "cuda:0")
            coded = encode(net,rows,"cuda:0",study)
            raw = read(root/f"secondary_{arm}_{seed}.jsonl.gz")
            path = out/f"{arm}_{seed}.jsonl.gz"
            data = coded
            if history_only:
                data = replace(coded, history=coded.history[:,-1:].expand_as(coded.history))
            evaluate(net.dynamics,data,rows,stats,seed,cfg,path)
            rebuilt = read(path)
            if raw.keys() != rebuilt.keys():
                raise ValueError("Replay altered the development cohort")
            keys = sorted(raw)
            scores = np.asarray([[raw[k]["score"],rebuilt[k]["score"]] for k in keys])
            top_error = None if history_only else float(np.max(np.abs(scores[:,0]-scores[:,1])))
            if top_error is not None and top_error > 1e-5:
                raise ValueError(f"Cannot reproduce independently generated paths: {top_error}")
            by_model[arm].append(scores)
            records.append(dict(arm=arm,seed=seed,rows=len(keys),sha256=ex.sha(path),checkpoint=ex.sha(checkpoint),
                                max_score_error=top_error,seconds=time.monotonic()-init))
            print(arm,seed,"memory" if history_only else "replay",top_error,flush=True)
    tests = None
    if history_only:
        c = {row["system"]: row["cluster"] for row in spec["validation"]}
        identities = [(k[0],c[k[0]],k[1],raw[k]["target"]) for k in keys]
        tests = {arm:paired_tasks(identities,*np.mean(v,axis=0).T,draws_seed=26123021) for arm,v in by_model.items()}
    ex.save(out/"summary.json",dict(records=records,tests=tests,seconds=time.monotonic()-start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("forecast","probe","replay","memory","replay_adjusted","memory_adjusted"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocol = read_protocol()
    if args.operation == "forecast":
        forecasts(protocol)
    elif args.operation == "probe":
        probes(protocol)
    else:
        replay(protocol,args.operation.startswith("memory"),calibrated=args.operation.endswith("_adjusted"))


if __name__ == "__main__":
    main()
