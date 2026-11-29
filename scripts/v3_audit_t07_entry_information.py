"""Test whether named T07 subgroups add native post-entry information."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from scripts import v3_rollout_t07_discrete as previous


source = previous.origin
read, readz, write, seal, digest, committed = previous.read, previous.readz, previous.write, previous.seal, previous.digest, previous.committed
DEST = previous.DEST.with_name("mdcath_v3_t07_entry_information_v1")
CONFIG, TABLE, PRED, RAW, SUMMARY, AUDIT = (DEST/n for n in ("config.json", "native_entries.json.gz", "predictions.json.gz",
                                                          "scores.json.gz", "summary.json", "audit.json"))
ARMS = ("target3", "target_time32", "end32", "interior32")
PAIRS = (("end32", "target3"), ("end32", "target_time32"), ("end32", "interior32"), ("interior32", "target_time32"))


def freeze():
    parent = previous.registered()
    dep = (Path(__file__), previous.CONFIG, source.PREFIX, *(source.training_file(i) for i in range(5)))
    keys = ("sequence_folds", "temperatures", "seed", "bootstrap_draws", "primary_interval", "threshold", "dwell", "horizon")
    write(CONFIG, dict(**{k: parent[k] for k in keys}, sources={str(p): digest(p) for p in dep},
        commit=source.origin.prior.git("rev-parse", "HEAD"), arms=ARMS, pairs=PAIRS,
        fit=dict(max_iter=96, max_leaf_nodes=15, min_samples_leaf=24, learning_rate=.06,
                 l2_regularization=.5, early_stopping=False, random_state=parent["seed"]),
        estimand="Continuation at the first native entry in an original T07 risk window, conditional on entry by ns 14. "
                 "Deduplicate source+temperature+replica+physical region+first-entry-frame. The diagnostic outcome is "
                 "whether that first entry is followed by two more native frames in the original loss band. It is "
                 "distinct from the primary repeated-entry-capable rollout event and never becomes a new task interface.",
        contrast="Fit temperature-specific probability probes independently of the outer sequence/source group. All arms "
                 "contain target three-frame history and static size/H-E. Equal auxiliary width uses a target finite "
                 "difference or the current relative loss of the original named disjoint end/interior supports. "
                 "Read only the three frames up to entry for features. No fitted models affect rollout or select new tasks.",
        materiality="Report Brier and log loss on all original eligible entries by held fold, temperature and replica. "
                    "Outer evaluation never fits, calibrates or selects. Keep the original 16 ns primary score unchanged."))


def cfg_read():
    cfg = read(CONFIG)
    if any(digest(Path(p)) != h for p,h in cfg["sources"].items()):
        raise ValueError("entry diagnostic dependency changed")
    return cfg


def project_native():
    cfg = cfg_read()
    committed(CONFIG, source.PREFIX, *(source.training_file(i) for i in range(5)))
    start = perf_counter()
    prefixes = {r["cluster"]: r["traces"] for r in readz(source.PREFIX)["rows"]}
    records = []
    for fold in range(5):
        for r in readz(source.training_file(fold))["rows"]:
            if cfg["sequence_folds"][r["cluster"]] != fold:
                raise ValueError("original cluster fold changed")
            for q,past in zip(r["traces"], prefixes[r["cluster"]],strict=True):
                key = [r["cluster"], q["temp"], q["replica"], q["query"]]
                if any(q[k] != past[k] for k in ("temp", "replica", "query", "size", "code", "capacity")):
                    raise ValueError("native readout addresses mismatch")
                total = np.asarray(q["total"], dtype=int)
                mask = 4*total >= q["size"]
                end, interior = (np.asarray(q["counts"][a], dtype=int) for a in ("end", "interior"))
                dedup = set()
                for start_ in past["origins"]:
                    width = cfg["horizon"]-cfg["dwell"]+1
                    reachable = np.flatnonzero(mask[start_+1:start_+1+width])
                    if not len(reachable):
                        continue
                    enter = int(start_+1+reachable[0])
                    if enter in dedup:
                        continue
                    if mask[enter-1] or len(total) < enter+3:
                        raise ValueError("entry is not a native crossing within scored support")
                    dedup.add(enter)
                    base = total[enter-2:enter+1]/q["size"]
                    center = q["capacity"]*total[enter]/q["size"]
                    packet = dict(id=[*key,enter], fold=fold, feature=[*base.tolist(), float(np.log(q["size"])), q["code"] == "H"],
                        aux=dict(target_time32=float(base[1]-.5*(base[0]+base[2])),
                                 end32=float((end[enter]-center)/q["size"]),
                                 interior32=float((interior[enter]-center)/q["size"])), y=bool(mask[enter+1:enter+3].all()))
                    records.append(packet)
    if not records or len({tuple(r["id"]) for r in records}) != len(records):
        raise ValueError("independent entry episodes duplicate or vanish")
    seal(TABLE, dict(config=digest(CONFIG), rows=records, wall_s=perf_counter()-start))


def arrays(rows, arm):
    x = np.asarray([r["feature"] for r in rows], dtype=float)
    return x if arm == "target3" else np.column_stack((x, [r["aux"][arm] for r in rows]))


def fit_predict(job):
    cfg, fold, cases = job
    reference = [r for r in cases if r["fold"] != fold]
    held = [r for r in cases if r["fold"] == fold]
    if {r["id"][0] for r in reference} & {r["id"][0] for r in held}:
        raise ValueError("projection and forecast split has sequence overlap")
    temp = held[0]["id"][1]
    start = perf_counter()
    fitted, p = {}, {}
    for arm in ARMS:
        learner = HistGradientBoostingClassifier(**cfg["fit"]).fit(arrays(reference, arm), [r["y"] for r in reference])
        p[arm] = learner.predict_proba(arrays(held, arm))[:,1].tolist()
        fitted[arm] = learner
    path = DEST/f"probe_{temp}_{fold}.joblib"
    with path.open("xb") as handle:
        joblib.dump(fitted, handle, compress=3)
    return dict(temp=temp,fold=fold, ids=[r["id"] for r in held], probability=p, path=str(path), sha=digest(path),
                fit_groups=sorted({r["id"][0] for r in reference}), wall_s=perf_counter()-start)


def predict():
    cfg = cfg_read()
    committed(TABLE)
    fixture = readz(TABLE)
    if fixture["config"] != digest(CONFIG):
        raise ValueError("original entry diagnostic table changed")
    bucket = defaultdict(list)
    for r in fixture["rows"]:
        bucket[r["id"][1]].append(r)
    started = perf_counter()
    tasks = ((cfg, fold, bucket[t]) for t in cfg["temperatures"] for fold in range(5))
    with ProcessPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(fit_predict,tasks))
    seal(PRED, dict(config=digest(CONFIG), dataset=digest(TABLE), folds=results, wall_s=perf_counter()-started))


def native_scores(pred):
    keys = {tuple(r["id"]): r for r in readz(TABLE)["rows"]}
    scores = []
    for block in pred["folds"]:
        for j,key in enumerate(block["ids"]):
            row = keys.pop(tuple(key))
            if row["fold"] != block["fold"] or key[0] in block["fit_groups"]:
                raise ValueError("leaked native entry prediction")
            p = {arm: block["probability"][arm][j] for arm in ARMS}
            scores.append(dict(key=key, y=row["y"], brier={a: (v-row["y"])**2 for a,v in p.items()},
                nll={a: float(-np.log(np.clip(v if row["y"] else 1.-v, 1e-12, 1.))) for a,v in p.items()}))
    if keys:
        raise ValueError("lost native entries in scoring")
    return scores


def summarize(cfg, raw):
    equal = source.origin.prior.equal_clusters
    output = {}
    for temp in cfg["temperatures"]:
        metrics = {}
        for replica in ("all",0,1):
            view = [r for r in raw if r["key"][1] == temp and (replica == "all" or replica == r["key"][2])]
            risk = equal((r["key"][0], [[r[k][a] for a in ARMS] for k in ("brier","nll")]) for r in view)
            index = np.random.default_rng(cfg["seed"]).integers(len(risk), size=(cfg["bootstrap_draws"], len(risk)))
            bounds = [(1-cfg["primary_interval"])/2, (1+cfg["primary_interval"])/2]
            table = {}
            for j,k in enumerate(("brier","nll")):
                pair = {}
                for a,b in PAIRS:
                    delta = risk[:,j,ARMS.index(a)]-risk[:,j,ARMS.index(b)]
                    pair[f"{a}-{b}"] = dict(delta=float(delta.mean()), ci=np.quantile(delta[index].mean(1),bounds).tolist())
                table[k] = dict(means=dict(zip(ARMS,risk[:,j].mean(0),strict=True)), paired=pair)
            metrics[str(replica)] = dict(**table, entries=len(view), clusters=len(risk), persistent=sum(r["y"] for r in view))
        output[str(temp)] = metrics
    return output


def checked():
    pred = readz(PRED)
    committed(PRED, *(Path(f["path"]) for f in pred["folds"]))
    if (pred["config"], pred["dataset"]) != (digest(CONFIG),digest(TABLE)) or any(
            digest(Path(f["path"])) != f["sha"] for f in pred["folds"]):
        raise ValueError("entry predictions changed before held scoring")
    return pred


def score():
    cfg, pred = cfg_read(), checked()
    rows = native_scores(pred)
    seal(RAW, rows)
    write(SUMMARY, dict(results=summarize(cfg, rows), prediction=digest(PRED), raw=digest(RAW)))


def verify():
    cfg, pred = cfg_read(), checked()
    committed(RAW, SUMMARY)
    known = {tuple(row["id"]): row for row in readz(TABLE)["rows"]}
    n = 0
    for f in pred["folds"]:
        rows = [known[tuple(k)] for k in f["ids"]]
        fitted = joblib.load(f["path"])
        for a in ARMS:
            if not np.array_equal(fitted[a].predict_proba(arrays(rows,a))[:,1],f["probability"][a]):
                raise ValueError("native entry probe probability did not replay")
            n += len(rows)
    actual = native_scores(pred)
    if actual != readz(RAW) or summarize(cfg,actual) != read(SUMMARY)["results"]:
        raise ValueError("independent continuation Brier did not replay")
    write(AUDIT, dict(exact=True, raw_episodes=len(actual), fold_probe_probabilities=n, fits=len(pred["folds"])))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "native", "forecast", "score", "verify"))
    args = parser.parse_args()
    {"freeze": freeze, "native": project_native, "forecast": predict, "score": score, "verify": verify}[args.stage]()
