"""Separate entry and persistent-event calibration in sealed T07 count rollouts."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import ndtr

from prism.v3.q3_free_dynamics import forecast_contact
from prism.v3.t07_discrete import DiscreteCounts
from scripts import v3_rollout_t07_discrete as run


OUT = run.DEST/"entry_and_dwell.json"
METHODS = ("native", "target_age", "previous_ema")


def indicators(path, size):
    inside = 4*path.astype(int) >= size
    possible = inside[..., :-2]
    entry = possible.any(axis=-1)
    event = np.lib.stride_tricks.sliding_window_view(inside, 3, axis=-1).all(-1).any(-1)
    return np.stack((entry, event), axis=-1)


def compute_fold(job):
    cfg, group, old_group, prefixes = job
    idx = group["index"]
    models = {k: DiscreteCounts(v["target_age"]) for k,v in run.readz(Path(group["fit"]))["models"].items()}
    old_fit = run.readz(Path(old_group["fit"]))["models"]
    sealed = {tuple(r["key"]): r for r in group["records"]}
    old_sealed = {tuple(r["key"]): r for r in old_group["records"]}
    reference = {(row["cluster"], trace["temp"], trace["replica"], trace["query"]): trace
                 for row in run.readz(run.origin.training_file(idx))["rows"] for trace in row["traces"]}
    data = []
    for row in prefixes:
        for trace in row["traces"]:
            if not trace["origins"]:
                continue
            key = (row["cluster"], trace["temp"], trace["replica"], trace["query"])
            a, b = sealed.pop(key), old_sealed.pop(key)
            size = trace["size"]
            kernel = f'{trace["temp"]}:{trace["code"]}'
            prefix = np.asarray(trace["total"], dtype=int)
            future = np.asarray(trace["origins"])[:, None]+np.arange(1,cfg["horizon"]+1)
            values = [[indicators(np.asarray(reference[key]["total"])[future], size)]]
            discrete, prior = [], []
            for j,seed in enumerate(cfg["seeds"]):
                rng = int.from_bytes(sha256(repr((*key, seed)).encode()).digest()[:8], "big")
                gaussian = np.random.default_rng(rng).standard_normal((len(prefix), cfg["draws"], cfg["horizon"], 2))
                uniform = np.minimum(ndtr(gaussian), np.nextafter(1., 0.))
                path, _ = models[kernel].generate(prefix, None, size, 0, uniform)
                target = forecast_contact(old_fit[kernel]["target_ema"], prefix/size, size, gaussian[..., 0], state_noise=True)
                if (sha256(path.tobytes()).hexdigest() != a["hashes"]["target_age"][j][0] or
                    sha256(target.tobytes()).hexdigest() != b["hashes"][f"target_ema:{seed}"][0]):
                    raise ValueError("entry audit would change an archived path")
                discrete.append(indicators(path, size).mean(axis=1))
                prior.append(indicators(target, size).mean(axis=1))
            values.extend((discrete, prior))
            metrics = np.stack([np.mean(x, axis=0) for x in values])
            for i, observed in enumerate(prefix[:, -1]):
                data.append((key[0], key[1], bool(observed == 0), metrics[:, i]))
    if sealed or old_sealed:
        raise ValueError("entry and dwell audit lost a risk window")
    return data


def summarize(cfg, rows):
    equal = run.origin.origin.prior.equal_clusters
    result = {}
    for temp in cfg["temperatures"]:
        result[str(temp)] = {}
        for subset in ("all", "zero", "nonzero"):
            active = [r for r in rows if r[1] == temp and (subset == "all" or r[2] == (subset == "zero"))]
            means = equal((r[0], r[3]) for r in active).mean(0)
            entry, persistent = means.T
            conditional = persistent/entry
            metrics = {a: dict(entry=float(entry[i]), event=float(persistent[i]), event_given_entry=float(conditional[i]),
                entry_term=float((entry[i]-entry[0])*conditional[0]),
                dwell_term=float(entry[i]*(conditional[i]-conditional[0]))) for i,a in enumerate(METHODS)}
            result[str(temp)][subset] = dict(windows=len(active), methods=metrics)
    return result


def audit():
    cfg = run.registered()
    run.committed(run.RAW, run.SUMMARY)
    manifest = run.checked()
    previous = run.origin.load_predictions()
    tick = perf_counter()
    items = zip(manifest["folds"], previous["folds"], run.split_prefix(cfg), strict=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows = [r for part in pool.map(compute_fold, ((cfg, a, b, p) for a,b,p in items)) for r in part]
    if len(rows) != 21596:
        raise ValueError("entry-decomposition cohort changed")
    run.write(OUT, dict(new=run.digest(run.PRED), prior=run.digest(run.origin.PRED), window_count=len(rows),
        summary=summarize(cfg, rows), walls=perf_counter()-tick,
        scope="Retrospective decomposition of 16 ns event probability. Entry means reaching the threshold by ns 14, "
              "the final possible starting time for 3-frame dwell. Conditional dwell means ever completing the original "
              "event by ns 16 given at least one eligible entry; it includes repeat entries. The additive terms are "
              "evaluated relative to the native trajectory probabilities using equal-cluster rates."))


if __name__ == "__main__":
    audit()
