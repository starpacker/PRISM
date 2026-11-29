"""Audit zero-boundary escape and event bias on sealed T07 held forecasts."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from prism.v3.q3_free_dynamics import forecast_contact
from prism.v3.q3_partition_memory import rollout
from scripts import v3_rollout_t07_additive_memory as run


OUT = run.DEST / "calibration_audit.json"
MODELS = ("target_h3", "target_ema", "end_qg32")
LEADS = (3, 4, 8, 12, 16)


def event_curve(paths, size):
    inside = 4*np.asarray(paths, dtype=int) >= size
    complete = np.lib.stride_tricks.sliding_window_view(inside, 3, axis=-1).all(-1)
    return np.logical_or.accumulate(complete, axis=-1)[..., np.asarray(LEADS)-3]


def diagnostic_fold(job):
    cfg, fold, prefixes, previous = job
    ckpt = run.readz(Path(fold["fit"]))
    held = run.readz(run.training_file(fold["index"]))["rows"]
    native = {(r["cluster"], q["temp"], q["replica"], q["query"]): q for r in held for q in r["traces"]}
    windows = {(r["cluster"], q["temp"], q["replica"], q["query"]): q for r in prefixes for q in r["traces"] if q["origins"]}
    rows = []
    for record in fold["records"]:
        key = tuple(record["key"])
        frame = windows.pop(key)
        old = np.asarray(frame["total"], dtype=int)
        subgroup = np.asarray(frame["counts"]["end"], dtype=int)
        current = old[:, -1]
        origins = np.asarray(record["origins"])
        size, capacity = frame["size"], frame["capacity"]
        models = ckpt["models"][f'{frame["temp"]}:{frame["code"]}']
        batch = {a: [] for a in MODELS}
        for seed in cfg["seeds"]:
            random = int.from_bytes(sha256(repr((*key, seed)).encode()).digest()[:8], "big")
            noise = np.random.default_rng(random).standard_normal((len(old), cfg["draws"], cfg["horizon"], 2))
            for a in MODELS[:2]:
                batch[a].append(forecast_contact(models[a], old/size, size, noise[..., 0], state_noise=True))
            batch["end_qg32"].append(rollout(models["end_qg32"], old, subgroup, size, capacity, noise)[0])
            for a in MODELS:
                if sha256(batch[a][-1].tobytes()).hexdigest() != record["hashes"][f"{a}:{seed}"][0]:
                    raise ValueError("calibration path differs from the sealed free path")
        generated = {a: np.stack(b) for a, b in batch.items()}
        reference = np.asarray(native[key]["total"], dtype=int)[origins[:, None]+np.arange(1, 1+cfg["horizon"])]
        truth = reference[:, 0]
        observed_event = np.asarray([previous[(*key, int(t))] for t in origins], dtype=float)
        curves = {a: event_curve(x, size).mean(axis=(0, 2)) for a, x in generated.items()}
        curves["native"] = event_curve(reference, size)
        if not np.array_equal(curves["native"][:, -1], observed_event):
            raise ValueError("exact count readout disagrees with original terminal label")
        path_predictions = {a: np.asarray(record["probability"][a]).mean(0) for a in (*MODELS, "end_g24")}
        for j, value in enumerate(current):
            native_step = (truth[j]-value)/size
            one_step = {a: (b[:, j, :, 0].astype(float)-value)/size for a, b in generated.items()}
            result = {a: dict(mean_delta=float(x.mean()), up=float((x > 0).mean()), down=float((x < 0).mean()),
                              absolute_delta=float(abs(x).mean())) for a, x in one_step.items()}
            result["native"] = dict(mean_delta=float(native_step), up=float(native_step > 0), down=float(native_step < 0),
                                    absolute_delta=float(abs(native_step)))
            rows.append(dict(cluster=key[0], temp=key[1], subset="zero" if value == 0 else "nonzero",
                steps=result, curve={a: x[j].tolist() for a, x in curves.items()},
                event=dict(native=float(observed_event[j]), **{a: float(x[j]) for a,x in path_predictions.items()})))
    if windows:
        raise ValueError("calibration audit lost T07 risk windows")
    return rows


def aggregate(cfg, rows):
    result = {}
    for temperature in cfg["temperatures"]:
        result[str(temperature)] = {}
        for subset in ("all", "zero", "nonzero"):
            active = [r for r in rows if r["temp"] == temperature and (subset == "all" or r["subset"] == subset)]
            if not active:
                raise ValueError("missing original T07 risk stratum")

            def average(values):
                return float(run.origin.prior.equal_clusters((r["cluster"], values(r)) for r in active).mean())

            step = {a: {k: average(lambda r: r["steps"][a][k]) for k in active[0]["steps"][a]}
                    for a in active[0]["steps"]}
            result[str(temperature)][subset] = dict(windows=len(active), clusters=len({r["cluster"] for r in active}),
                steps=step, event={a: average(lambda r: r["event"][a]) for a in active[0]["event"]},
                curves={a: [average(lambda r: r["curve"][a][j]) for j in range(len(LEADS))] for a in active[0]["curve"]})
    return result


def audit():
    cfg, _, _ = run.registered()
    run.committed(run.RAW, run.SUMMARY)
    before = run.load_predictions()
    prefixes = run.readz(run.PREFIX)["rows"]
    labels = {tuple(r["key"]): r["onset"] is not None for r in run.readz(run.RAW)}
    tick = perf_counter()
    blocks = []
    for f in before["folds"]:
        keys = {r["cluster"] for r in prefixes if cfg["sequence_folds"][r["cluster"]] == f["index"]}
        blocks.append((cfg, f, [r for r in prefixes if r["cluster"] in keys], {k: v for k, v in labels.items() if k[0] in keys}))
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows = [r for subset in pool.map(diagnostic_fold, blocks) for r in subset]
    if len(rows) != 21596:
        raise ValueError("calibration audit changed T07 denominator")
    run.write(OUT, dict(predictions=run.digest(run.PRED), raw=run.digest(run.RAW), cumulative_dwell_leads=LEADS,
        results=aggregate(cfg, rows), wall_s=perf_counter()-tick,
        scope="Retrospective exact count audit. Three free trajectories are regenerated with exact sealed hashes. Native continuation "
              "is evaluated afterward for those risk windows to assess first-step and multiple-duration calibration. "
              "No audit metric was used for fitting or selection."))

if __name__ == "__main__":
    audit()
