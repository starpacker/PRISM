"""Outcome-informed potential of each fixed ATLAS candidate bank, by task and track."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import traceback

import numpy as np

from scripts import v2_audit_atlas_physical_torsion as archive
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_task_coverage as coverage


BASE = Path("results/benchmark")
SOURCE = BASE/"atlas_multitask_foldwise_t11_v1"
T11_CONTROL = BASE/"atlas_t11_onset_memory_v1"
TOLERANCE = 1e-12
SIZES = (1, 4, 8)
REPEATS = 32
SUBSET_SEED = 20261221
BOOTSTRAPS = 5000
ORACLES = ("oracle_all", "oracle_held")
KEYS = ("system", "replica", "cluster", "track", "query", "family", "kind", "origin")


def oracle_scores(banks):
    """Every row contains one fixed outcome and STOP plus physical routes, evaluated on three seeds."""
    banks = np.asarray(banks, dtype=float)
    if banks.ndim != 3 or banks.shape[1] < 1 or banks.shape[-1] != 3 or not np.isfinite(banks).all():
        raise ValueError("expected a finite (window, route including STOP, 3 seeds) array")
    means = banks.mean(axis=-1)
    minimum = means.min(axis=1)
    full = means <= minimum[:,None] + TOLERANCE
    # Average the two remaining draws explicitly, to avoid subtractive rounding when resolving a tie.
    other_means = np.stack([banks[..., [j for j in range(3) if j != held]].mean(axis=-1) for held in range(3)], axis=-1)
    held = other_means <= other_means.min(axis=1, keepdims=True) + TOLERANCE
    by_seed = banks <= banks.min(axis=1, keepdims=True) + TOLERANCE
    return dict(full_mean=minimum, full_mask=full, held_mask=held, individual_mask=by_seed,
                all_seed_scores=(full[...,None]*banks).sum(axis=1)/full.sum(axis=1)[:,None],
                held_seed_scores=(held*banks).sum(axis=1)/held.sum(axis=1))


def origin_permutations(row, names):
    """Same outcome-blind nested physical subsets for the three descriptions on one origin."""
    if len(names) != len(set(names)) or len(names) < max(SIZES):
        raise ValueError("expected uniquely named static routes covering all subset sizes")
    token = [SUBSET_SEED, row["system"], row["replica"], row["origin"]]
    seed = int.from_bytes(sha256(json.dumps(token).encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    lexical = np.argsort(np.asarray(names), kind="stable")
    # The bank's column zero is STOP in every subset.
    return np.stack([1+lexical[rng.permutation(len(names))] for _ in range(REPEATS)])


def window_diagnostics(row, bank, names, scores):
    bank = np.asarray(bank)
    if bank.shape != (1+len(names),3) or abs(scores["target_stream"]-np.mean(bank[0])) > 1e-12:
        raise ValueError("a candidate or target-only control does not match the bank")
    result = oracle_scores(bank[None])
    all_seeds, held_seeds = result["all_seed_scores"][0], result["held_seed_scores"][0]
    full, held, individual = (result[k][0] for k in ("full_mask", "held_mask", "individual_mask"))
    if abs(all_seeds.mean()-result["full_mean"][0]) > TOLERANCE:
        raise ValueError("chosen all-seed tied set does not achieve the declared minimum")
    unique = held.sum(axis=0) == 1
    if np.all(unique):
        old = trial.held_seed_oracle(bank[None], np.arange(-1,len(names)))[0]
        if abs(old-held_seeds.mean()) > TOLERANCE:
            raise ValueError("unique winners disagree with original held-seed diagnostic")
    means = np.sort(bank.mean(axis=1))
    pairs = ((0,1), (0,2), (1,2))
    independent_agreement = np.mean([(individual[:,i] & individual[:,j]).sum() /
                            (individual[:,i].sum()*individual[:,j].sum()) for i,j in pairs])
    n_aux = len(names)
    seed_noise = np.std(bank[1:] - bank[0], axis=1, ddof=1)/np.sqrt(3.)
    data = dict(row, scores=dict(scores, oracle_all=float(result["full_mean"][0]), oracle_held=float(held_seeds.mean())),
        oracle_all_seeded=all_seeds.tolist(), oracle_held_seeded=held_seeds.tolist(),
        full_winners=np.flatnonzero(full).tolist(), held_winners=[np.flatnonzero(held[:,i]).tolist() for i in range(3)],
        single_seed_winners=[np.flatnonzero(individual[:,i]).tolist() for i in range(3)],
        stability=dict(n_aux=n_aux, full_unique=float(full.sum()==1), mean_full_tie_size=int(full.sum()),
            held_unique_rate=float(unique.mean()), all_three_share_any_winner=float(individual.all(axis=1).any()),
            pairwise_single_seed_agreement_probability=float(independent_agreement),
            two_seed_winner_optimal_on_held_probability=float(np.mean((held & individual).sum(axis=0)/held.sum(axis=0))),
            full_stop_selection_probability=float(full[0]/full.sum()),
            held_stop_selection_probability=float(np.mean(held[0]/held.sum(axis=0))),
            best_second_gap=float(means[1]-means[0]), mean_paired_gain_seed_se=float(seed_noise.mean()),
            held_minus_all=float(held_seeds.mean()-means[0])),
        deltas={}, subsets={})
    for oracle in ORACLES:
        data["deltas"][oracle] = {name:data["scores"][oracle]-value for name,value in scores.items()}
    permutations = origin_permutations(row,names)
    for size in SIZES:
        ix = np.column_stack((np.zeros(REPEATS, dtype=int), permutations[:,:size]))
        subset = oracle_scores(bank[ix])
        data["subsets"][str(size)] = dict(oracle_all=float(subset["full_mean"].mean()),
            oracle_held=float(subset["held_seed_scores"].mean()))
    data["subsets"]["all"] = {name:data["scores"][name] for name in ORACLES}
    return data


def panel_summary(rows):
    # One system per family and cluster in this benchmark. Still respect the two-level macro protocol.
    buckets = defaultdict(lambda: defaultdict(list))
    for row in rows:
        buckets[row["cluster"]][row["system"]].append(row)
    clusters = {}
    def flatten(row):
        fields = dict(row["scores"])
        fields.update(("metric/"+k,v) for k,v in row["stability"].items())
        fields.update((f"subset/{size}/{name}",v) for size,by_name in row["subsets"].items() for name,v in by_name.items())
        fields.update((f"delta/{arm}/{ref}",v) for arm,values in row["deltas"].items() for ref,v in values.items())
        return fields
    columns = list(flatten(rows[0]))
    for cluster, systems in sorted(buckets.items()):
        protein_means = []
        for system_rows in systems.values():
            values = [flatten(row) for row in system_rows]
            if any(v.keys()!=set(columns) for v in values):
                raise ValueError("methods or metrics differ across a paired panel")
            protein_means.append([np.mean([v[name] for v in values]) for name in columns])
        clusters[cluster] = np.mean(protein_means, axis=0).tolist()
    array = np.asarray(list(clusters.values()))
    rng = np.random.default_rng(controls.BOOTSTRAP_SEED)
    draws = rng.integers(len(array), size=(BOOTSTRAPS, len(array)))
    macro = {}
    for i,name in enumerate(columns):
        values = array[:,i]
        macro[name] = dict(mean=float(values.mean()), ci95=np.quantile(values[draws].mean(axis=1), [.025,.975]).tolist())
    return dict(windows=len(rows), clusters=len(clusters), macro=macro, column_order=columns, cluster_means=clusters,
        pooled=dict(full_unique=sum(len(r["full_winners"]) == 1 for r in rows),
            held_unique=sum(len(w) == 1 for r in rows for w in r["held_winners"]),
            all_three_share_any_winner=sum(r["stability"]["all_three_share_any_winner"] for r in rows),
            full_stop_in_best_set=sum(0 in r["full_winners"] for r in rows)))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = {k:args.out.with_suffix(ext) for k,ext in (("config",".config.json"),("raw",".raw.json.gz"),
                                  ("summary",".summary.json"),("failure",".failure.json"))}
    if any(p.exists() for p in paths.values()):
        raise FileExistsError(args.out)
    source, _ = archive.checked_run(SOURCE)
    direct, _ = archive.checked_run(T11_CONTROL)
    parent = json.loads(SOURCE.with_suffix(".config.json").read_bytes())
    deps = [p.with_suffix(ext) for p in (SOURCE,T11_CONTROL) for ext in (".config.json",".fit.json",".raw.json.gz",".summary.json",".replay.json")]
    deps.append(SOURCE.with_suffix(".fold_replay.json"))
    cfg = dict(schema="prism-atlas-candidate-potential-v1", precondition="outcome-informed diagnostic on the same native future only",
        parents={str(p):coverage._digest(p) for p in deps}, source_sha256=coverage._digest(Path(__file__)),
        code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        alternatives="pure target (index 0) plus all registered physical auxiliaries in original bank order (indices 1..K)",
        all_seed_oracle="minimum three-seed mean per window; near-tied alternatives evenly weighted for seed-level breakdown",
        held_seed_oracle="for each of the three draws, select using two other draws and the same realized future, then score the withheld draw",
        ties=dict(abs_tolerance=TOLERANCE, score_rule="uniform mixture over tied indices; no preference for STOP, proposal order or task"),
        subsets=dict(sizes=SIZES, full=True, repeats=REPEATS, seed=SUBSET_SEED,
            ordering="sort physical proposal names, rank by seeded permutation of system/replica/origin, nest without replacement; STOP always present"),
        training=dict(folds="held R1 folds", paths_per_seed=parent["training_paths_per_seed"]),
        development=parent["rollout"], paired_cluster_bootstrap=dict(seed=controls.BOOTSTRAP_SEED, draws=BOOTSTRAPS, pointwise=.95))
    coverage._write(paths["config"],cfg)
    started, digest = perf_counter(), coverage._digest(paths["config"])
    try:
        by_t11 = {controls._window_key(row):row for row in direct}
        layouts = {controls._case_key(l["record"]):[c["name"] for c in l["candidates"]] for l in source["layouts"]}
        training, development = [], []
        for block in source["training"]:
            for row, bank in zip(block["identities"],block["candidate_scores_seeded"],strict=True):
                if row["track"] != "train" or row["replica"] != 1:
                    raise ValueError("OOF utility diagnostics require held R1 only")
                scores = dict(target_stream=float(np.mean(bank[0])))
                ident = dict({k:row[k] for k in KEYS}, fold=block["fold"])
                training.append(window_diagnostics(ident, bank, block["candidates"], scores))
        for row in source["rows"]:
            ident = {k:row[k] for k in KEYS}
            name = "from_"+row["family"]
            scores = {k:row["scores"][k] for k in ("target_stream","target_history_var","from_T02","from_T04","from_T11","learned_stop")}
            scores["deployable_own"] = scores[name]
            if row["family"] == "T04":
                scores.update((k,row["scores"][k]) for k in ("direct_hgb","hgb_ema_rms3"))
            if row["family"] == "T11":
                ref = by_t11.pop(controls._window_key(row))
                if (ref["event_lead"] != row["event_lead"] or
                        abs(ref["scores"]["target_history_var"]-scores["target_history_var"]) > 1e-12):
                    raise ValueError("direct T11 controls use different outcomes or pairing")
                scores.update((k,ref["scores"][k]) for k in ("hgb21_cdf","hgb3_cdf"))
                if "legacy_var21" in row["scores"]:
                    scores["legacy_var21"] = row["scores"]["legacy_var21"]
            development.append(window_diagnostics(ident, row["candidate_scores"], layouts[controls._case_key(row)], scores))
        if by_t11 or len(development)!=2886 or len(training)!=687:
            raise ValueError("incomplete fixed denominator")
        groups = defaultdict(list)
        for row in training+development:
            groups[row["track"],row["family"]].append(row)
        summary = {}
        for (track,family), rows in sorted(groups.items()):
            summary.setdefault(track,{})[family] = panel_summary(rows)
        with paths["raw"].open("xb") as stream, gzip.GzipFile(fileobj=stream,mode="wb",mtime=0) as z:
            z.write(json.dumps(dict(training=training,development=development),allow_nan=False,separators=(",",":")).encode())
        coverage._write(paths["summary"],dict(config_sha256=digest,raw_sha256=coverage._digest(paths["raw"]),failures=[],
            elapsed_s=perf_counter()-started, train_windows=len(training), development_windows=len(development), panels=summary))
        print("scored",len(training),"OOF and",len(development),"development candidate banks")
    except Exception:
        coverage._write(paths["failure"],dict(config_sha256=digest,elapsed_s=perf_counter()-started,error=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
