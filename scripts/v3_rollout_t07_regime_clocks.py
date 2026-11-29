"""Replace the exact-count dwell slot with state-band clocks in the frozen T07 folds."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import ndtr

from prism.v3.t07_regime_clocks import RegimeCounts, fit_regime_counts
from scripts import v3_rollout_t07_discrete as previous
from scripts.v3_audit_t07_discrete_events import indicators


source = previous.origin
read, readz, write, seal, digest, committed = previous.read, previous.readz, previous.write, previous.seal, previous.digest, previous.committed
DEST = previous.DEST.with_name("mdcath_v3_t07_regime_clocks_v1")
CONFIG, PRED, RAW, SUMMARY, AUDIT = (DEST/n for n in ("config.json", "forecast.json.gz", "scores.json.gz", "summary.json", "audit.json"))
ARMS = ("target_band", "target_zero", "end_band", "interior_band", "end_blind")
PARENT = ("target_age", "target_no_age", "end_age", "interior_age", "target_variance", "historical_direct_h3")
PAIRS = (("target_band", "target_age"), ("target_zero", "target_age"), ("target_band", "target_no_age"),
         ("target_band", "target_variance"), ("target_band", "historical_direct_h3"), ("end_band", "end_age"),
         ("end_band", "target_band"), ("end_band", "interior_band"), ("end_band", "end_blind"))
BUILD = {"target_band": ("target_age", None, "band"), "target_zero": ("target_age", None, "zero"),
         "end_band": ("end_age", "end", "band"), "interior_band": ("interior_age", "interior", "band")}


def freeze():
    old = previous.registered()
    old_paths = previous.checked()
    files = (Path(__file__), Path("prism/v3/t07_regime_clocks.py"), Path("prism/v3/t07_discrete.py"),
             Path("prism/v3/t07_additive.py"), Path("scripts/v3_audit_t07_discrete_events.py"),
             previous.CONFIG, previous.PRED, previous.RAW, previous.SUMMARY, source.PREFIX,
             *(source.training_file(i) for i in range(5)), *(Path(a["fit"]) for a in old_paths["folds"]))
    metrics = ("sequence_folds", "temperatures", "seed", "seeds", "draws", "bootstrap_draws", "width", "horizon",
               "dt", "threshold", "dwell", "primary_interval", "brier_minimum", "recursions")
    write(CONFIG, dict(**{k: old[k] for k in metrics}, source={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files},
        commit=source.origin.prior.git("rev-parse", "HEAD"), arms=ARMS, references=PARENT, pairs=PAIRS, persistent_bytes=32,
        state="Same four float64 values. Conserve current total and both physical memories. Replace age of exact count "
              "with causal age of zero/nonzero or zero plus three fixed fractional bands. Bands are thirds of physical "
              "capacity, not the scoring threshold. Age bins, cap, EMA, sampling, and priors otherwise match the parent. "
              "A parent-fitted conditional subgroup law is unchanged. Per-arm physical addresses are identical to parent.",
        scope="Repeated 21,596 native training-fold-held risk windows, five folds by sequence/source. Train only on other "
              "four folds. The original 3-frame prefix determines observed age, and closed-loop generations update it "
              "from generated counts. No development, final confirmation or post-origin frame is accessed at forecasting.",
        criteria="Original terminal 16 ns Brier and >=0.01 spatial gain with adjusted intervals and both replicas. "
                 "Archive probability of entry by 14 ns and completion given entry as physical diagnostics only. "
                 "Do not select clocks on held outcomes."))


def registered():
    cfg = read(CONFIG)
    if any(digest(Path(p)) != v for p,v in cfg["source"].items()):
        raise ValueError("T07 regime-clock source or prediction changed")
    return cfg


def fit_models(cfg, idx, parent, held):
    sets = [r for j in range(5) if j != idx for r in readz(source.training_file(j))["rows"]]
    groups = {r["cluster"] for r in sets}
    if groups != set(parent["groups"]) or groups & {r["cluster"] for r in held}:
        raise ValueError("regime clock fitting overlaps a held cluster")
    protocols = defaultdict(list)
    for site in sets:
        for row in site["traces"]:
            protocols[f'{row["temp"]}:{row["code"]}'].append(row)
    results = {}
    for cell, current in protocols.items():
        arms = {}
        for name,(old,role,clock) in BUILD.items():
            traces = [(q["total"], None if role is None else q["counts"][role], q["size"], 0 if role is None else q["capacity"])
                      for q in current]
            arms[name] = fit_regime_counts(traces, spatial=role is not None, clock=clock,
                parent=parent["models"][cell][old], width=cfg["width"], recursions=cfg["recursions"])
        results[cell] = arms
    return results, sorted(groups)


def compiled(models):
    return {key: {arm: RegimeCounts(spec) for arm,spec in table.items()} for key,table in models.items()}


def predict(cfg, kernels, row, packet):
    key = [row["cluster"], packet["temp"], packet["replica"], packet["query"]]
    q = np.asarray(packet["total"], dtype=int)
    member = {role: np.asarray(v, dtype=int) for role,v in packet["counts"].items()}
    size, capacity = packet["size"], packet["capacity"]
    probabilities, hashes = defaultdict(list), defaultdict(list)
    for seed in cfg["seeds"]:
        rng = int.from_bytes(sha256(repr((*key,seed)).encode()).digest()[:8], "big")
        shared = np.random.default_rng(rng).normal(size=(len(q), cfg["draws"], cfg["horizon"], 2))
        uniform = np.minimum(ndtr(shared), np.nextafter(1., 0.))
        for arm in ARMS:
            which = "end_band" if arm == "end_blind" else arm
            region = BUILD[which][1]
            path, local = kernels[which].generate(q, member.get(region), size, capacity if region else 0,
                                                  uniform, ignore_group=arm == "end_blind")
            joint = indicators(path, size).mean(axis=1)
            hashes[arm].append([sha256(path.tobytes()).hexdigest()])
            if local is not None:
                complement = path.astype(int)-local
                if np.any((complement < 0) | (complement > size-capacity)) or np.any(local > capacity):
                    raise ValueError("clock updates left additive count support")
                hashes[arm][-1].append(sha256(local.tobytes()).hexdigest())
            probabilities[arm].append(joint.tolist())
    return dict(key=key, origins=packet["origins"], hashes=hashes, probabilities=probabilities)


def predict_fold(job):
    cfg, f, held = job
    idx = f["index"]
    start = perf_counter()
    weights, groups = fit_models(cfg, idx, readz(Path(f["fit"])), held)
    path = DEST/f"fit_{idx}.json.gz"
    seal(path, dict(config=digest(CONFIG), fit_groups=groups, weights=weights))
    fit_wall = perf_counter()-start
    models = compiled(weights)
    forecasts = [predict(cfg, models[f'{q["temp"]}:{q["code"]}'], r, q) for r in held for q in r["traces"] if q["origins"]]
    return dict(index=idx, model=str(path), hash=digest(path), forecasts=forecasts, fit_s=fit_wall, wall_s=perf_counter()-start)


def forecast(workers):
    cfg = registered()
    committed(CONFIG, source.PREFIX)
    old = previous.checked()
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = ((cfg, f, held) for f,held in zip(old["folds"], previous.split_prefix(cfg), strict=True))
        blocks = list(pool.map(predict_fold, jobs))
    seal(PRED, dict(config=digest(CONFIG), folds=blocks, wall_s=perf_counter()-start, fit_source=digest(previous.PRED)))


def checked():
    pred = readz(PRED)
    committed(PRED, *(Path(x["model"]) for x in pred["folds"]))
    if (pred["config"], pred["fit_source"]) != (digest(CONFIG), digest(previous.PRED)) or any(
            digest(Path(x["model"])) != x["hash"] for x in pred["folds"]):
        raise ValueError("sealed regime-clock fits or predictions changed")
    return pred


def native_score(cfg, predictions):
    reference = {tuple(r["key"]): r for r in readz(previous.RAW)}
    records = []
    for f in predictions["folds"]:
        idx = f["index"]
        held = {(r["cluster"], q["temp"], q["replica"], q["query"]): q
                for r in readz(source.training_file(idx))["rows"] for q in r["traces"]}
        for item in f["forecasts"]:
            base = tuple(item["key"])
            orig = item["origins"]
            data = held[base]
            sq = np.asarray(data["total"])[np.asarray(orig)[:, None]+np.arange(1,cfg["horizon"]+1)]
            actual = indicators(sq, data["size"])
            probabilities = {a: np.asarray(v) for a,v in item["probabilities"].items()}
            means = {a: p.mean(axis=0) for a,p in probabilities.items()}
            for i,t in enumerate(orig):
                key = (*item["key"],t)
                old = reference.pop(key)
                y = float(old["onset"] is not None)
                if y != float(actual[i, -1]):
                    raise ValueError("new diagnostic does not match original terminal label")
                losses = {a: float(((p[:,i,1]-y)**2).mean()) for a,p in probabilities.items()}
                losses.update({a: old["loss"][a] for a in PARENT})
                records.append(dict(key=list(key), initial_zero=old["initial_zero"], onset=old["onset"], loss=losses,
                    visit=dict(native=actual[i].astype(float).tolist(), **{a: v[i].tolist() for a,v in means.items()})))
    if reference or len(records) != 21596:
        raise ValueError("regime comparison changed held risk denominator")
    return records


def summarize(cfg, scored):
    equal = source.origin.prior.equal_clusters
    result = {}
    all_arms = (*ARMS, *PARENT)
    for temp in cfg["temperatures"]:
        cohort = [r for r in scored if r["key"][1] == temp]
        replicas = {}
        for rep in ("all", 0, 1):
            rows = [r for r in cohort if rep == "all" or r["key"][2] == rep]
            grid = equal((r["key"][0], [r["loss"][a] for a in all_arms]) for r in rows)
            bootstrap = np.random.default_rng(cfg["seed"]).integers(len(grid), size=(cfg["bootstrap_draws"],len(grid)))
            interval = [(1-cfg["primary_interval"])/2, (1+cfg["primary_interval"])/2]
            contrasts = {}
            for a,b in PAIRS:
                d = grid[:,all_arms.index(a)]-grid[:,all_arms.index(b)]
                contrasts[f"{a}-{b}"] = dict(delta=float(d.mean()), ci=np.quantile(d[bootstrap].mean(1),interval).tolist())
            replicas[str(rep)] = dict(means=dict(zip(all_arms,grid.mean(0),strict=True)), windows=len(rows),
                clusters=len(grid), contrasts=contrasts)
        path = {}
        for condition in ("all", "zero", "nonzero"):
            rows = [r for r in cohort if condition == "all" or r["initial_zero"] == (condition == "zero")]
            rates = {a: equal((r["key"][0], r["visit"][a]) for r in rows).mean(0) for a in ("native", *ARMS)}
            path[condition] = {a: dict(entry=float(h), event=float(d), event_given_entry=float(d/h)) for a,(h,d) in rates.items()}
        result[str(temp)] = dict(brier=replicas, path=path)
    return result


def score():
    cfg, pred = registered(), checked()
    tick = perf_counter()
    rows = native_score(cfg, pred)
    seal(RAW, rows)
    write(SUMMARY, dict(summary=summarize(cfg, rows), raw=digest(RAW), forecast=digest(PRED), wall_s=perf_counter()-tick))


def verify_fold(job):
    cfg, f, held = job
    models = compiled(readz(Path(f["model"]))["weights"])
    prior = iter(f["forecasts"])
    n = 0
    for r in held:
        for q in r["traces"]:
            if q["origins"]:
                after = predict(cfg, models[f'{q["temp"]}:{q["code"]}'], r, q)
                if after != next(prior):
                    raise ValueError("count regimes fail exact closed-loop replay")
                n += sum(len(h) for seeds in after["hashes"].values() for h in seeds)
    if next(prior, None) is not None:
        raise ValueError("regime replay lost a trajectory")
    return n


def verify(workers):
    cfg, pred = registered(), checked()
    committed(RAW, SUMMARY)
    jobs = ((cfg,f,held) for f,held in zip(pred["folds"], previous.split_prefix(cfg), strict=True))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        hashes = sum(pool.map(verify_fold, jobs))
    rows = native_score(cfg, pred)
    if rows != readz(RAW) or summarize(cfg, rows) != read(SUMMARY)["summary"]:
        raise ValueError("independent native score did not replay")
    write(AUDIT, dict(exact=True, windows=len(rows), physical_hashes=hashes, folds=5))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "forecast", "score", "verify"))
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.stage in ("forecast", "verify"):
        {"forecast": forecast, "verify": verify}[args.stage](args.workers)
    else:
        {"freeze": freeze, "score": score}[args.stage]()
