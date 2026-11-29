"""Seal T16 empirical-block development forecasts from legal prefixes, then score them against the archived kernels."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from prism.v3 import t16_dual_critics as kernel
from prism.v3 import t16_empirical_blocks as blocks
from scripts import v3_mdcath_t16_dual_critics as critics
from scripts import v3_mdcath_t16_empirical_blocks as select
from scripts import v3_mdcath_t16_expansion as expansion


io = critics.io
DEST = select.DEST
CONFIG, PRED, RAW, SUMMARY = (DEST / n for n in ("forecast_config.json", "forecasts.json.gz", "scores.json.gz", "summary.json"))
TRACKS = ("unseen", "replica4")
CONTRASTS = (("roll/state", "roll/blocks"), ("roll/var", "roll/blocks"), ("rep/history", "roll/blocks"),
             ("roll/repaired", "roll/blocks_repaired"))


def freeze():
    if CONFIG.exists():
        raise FileExistsError(CONFIG)
    sel = io.READZ(select.FIT)
    base, _, _ = critics.registered()
    io.committed(select.CONFIG, select.FIT, critics.CONFIG, critics.PREFIX, critics.PRED, critics.RAW, critics.SUMMARY)
    sources = (Path(__file__), Path(blocks.__file__), Path(kernel.__file__), select.CONFIG, select.FIT,
               critics.CONFIG, critics.PREFIX, critics.PRED, critics.RAW)
    io.WRITE(CONFIG, dict(
        commit=io.support.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): io.DIGEST(p) for p in sources},
        independent_labels=base["independent_labels"], chunk=sel["chosen_chunk"],
        draws=64, seeds=base["seeds"], permutations=base["permutations"], bootstrap_seed=base["bootstrap_seed"],
        bootstrap_draws=base["bootstrap_draws"], horizon=base["horizon"], physical_leads=base["physical_leads"],
        event_thresholds=base["event_thresholds"], dwell=base["dwell"], lead_count=base["lead_count"],
        minimum_brier_gain=base["minimum_brier_gain"],
        donors="fit groups of the frozen expansion; the query sequence group is excluded, which also removes the "
               "query protein for replica4 windows. The archived kernels were fit on the same fit groups without "
               "that exclusion, so the comparison is conservative for the blocks.",
        scoring="Gain is archived-arm loss minus blocks loss; positive favours the blocks. Cluster bootstrap over "
                "sequence groups, Bonferroni interval over contrasts and tracks.",
        status="Development windows only. Confirmation unopened. No free rollout beyond the registered T16 windows."))


def registered():
    cfg = json.loads(CONFIG.read_bytes())
    if any(io.DIGEST(Path(p)) != d for p, d in cfg["sources"].items()):
        raise ValueError("frozen T16 empirical forecast sources changed")
    return cfg


def forecast():
    cfg = registered()
    sel = select.registered()
    start = perf_counter()
    rows = [r for r in io.READZ(critics.PREFIX)["rows"] if r["track"] in TRACKS]
    bank = blocks.build_bank(select.fit_traces(None), max_block=sel["max_block"], stride=sel["stride"])
    model = blocks.EmpiricalBlocks(bank)
    state, static, origins, capacity = critics.preparation(rows)
    groups = [r["cluster"] for r in rows]
    leads = np.asarray(cfg["physical_leads"]) - 1
    out = []
    for seed in cfg["seeds"]:
        uniforms = np.random.default_rng(seed).random((len(rows), cfg["draws"], cfg["horizon"]))
        paths = model.rollout(state, static, origins, capacity, groups, uniforms, block=cfg["chunk"],
                              neighbours=sel["neighbours"], relaxation=sel["relaxation"])
        joint, marginal = critics.path_readout(paths, cfg)
        rng = np.random.default_rng(seed + 4901)
        repaired = []
        for _ in range(cfg["permutations"]):
            partner = kernel.re_pair(paths, rng)
            predicted, permuted = critics.path_readout(partner, cfg)
            if not np.array_equal(permuted, marginal):
                raise ValueError("T16 re-pairing changed an empirical marginal")
            repaired.append(predicted)
        out.append(dict(joint=joint.tolist(), marginal=marginal.tolist(), lead_samples=paths[:, :, leads].tolist(),
                        repaired=np.stack(repaired, axis=1).tolist(),
                        sha256=[sha256(p.tobytes()).hexdigest() for p in paths]))
    io.seal(PRED, dict(keys=[critics.identity(r) for r in rows], physical=out, chunk=cfg["chunk"],
                       bank_anchors=int(len(bank["index"])), bank_sha256=sha256(bank["points"].tobytes()).hexdigest(),
                       prefix=io.DIGEST(critics.PREFIX), wall_s=perf_counter()-start))


def score():
    cfg = registered()
    io.committed(PRED, *map(Path, cfg["independent_labels"]))
    for k, v in cfg["independent_labels"].items():
        if io.support.git("rev-parse", f"HEAD:{k}") != v:
            raise ValueError("T16 expected independent labels changed")
    p = io.READZ(PRED)
    old_raw = {tuple(r["key"]): r for r in io.READZ(critics.RAW)}
    labels = {critics.identity(r): r for r in io.READZ(expansion.LABELS)["rows"]
              if r["horizon"] == cfg["horizon"] and r["eligible"] and r["track"] in TRACKS}
    native = critics.values_by_trajectory(io.READZ(expansion.DEVELOPMENT))
    rows = [r for r in io.READZ(critics.PREFIX)["rows"] if r["track"] in TRACKS]
    critics.verify_prefixes(rows, native)
    keys = [tuple(k) for k in p["keys"]]
    if keys != [critics.identity(r) for r in rows] or set(keys) != set(labels) or set(keys) != set(old_raw):
        raise ValueError("T16 scored windows differ from the frozen eligible risk set")
    index = np.asarray(cfg["physical_leads"]) - 1
    scored = []
    for i, key in enumerate(keys):
        row, cap = labels[key], labels[key]["identifiable_through"]
        if not cap:
            continue
        target = row["event_lead"]
        truth = native[key[:-1]][key[-1]+1:key[-1]+1+cfg["horizon"]]
        valid = index < len(truth)
        seeds = p["physical"]
        risk = {"roll/blocks": float(np.mean([kernel.onset_loss(s["joint"][i], target, cap) for s in seeds])),
                "roll/blocks_repaired": float(np.mean([kernel.onset_loss(z, target, cap)
                                                       for s in seeds for z in s["repaired"][i]]))}
        old = old_raw[key]["risk"]
        risk.update({k: old[k] for k in ("roll/state", "roll/var", "rep/history", "roll/repaired")})
        crps_blocks = np.mean([critics.crps(np.asarray(s["lead_samples"][i])[:, valid], truth[index[valid]])
                               for s in seeds], axis=0)
        marginal = [float(np.mean([kernel.onset_loss(s["marginal"][i][j], y, cap) for s in seeds]))
                    for j, y in enumerate(row["components"])]
        scored.append(dict(key=key, risk=risk, crps=crps_blocks.tolist(), valid=valid.tolist(),
                           marginal=marginal, old_marginal=old_raw[key]["marginal"], old_crps=old_raw[key]["physical"]))
    io.seal(RAW, scored)
    summary = {}
    interval = .05 / (len(CONTRASTS) * len(TRACKS))
    for track in TRACKS:
        rs = [r for r in scored if r["key"][0] == track]
        groups = sorted({r["key"][2] for r in rs})
        cells = [[r for r in rs if r["key"][2] == g] for g in groups]
        rng = np.random.default_rng(cfg["bootstrap_seed"])
        draw = rng.integers(len(cells), size=(cfg["bootstrap_draws"], len(cells)))
        names = tuple(rs[0]["risk"])
        matrix = np.array([[np.mean([r["risk"][a] for r in c]) for a in names] for c in cells])
        paired = {}
        for old_arm, new_arm in CONTRASTS:
            d = matrix[:, names.index(old_arm)] - matrix[:, names.index(new_arm)]
            paired[f"{old_arm} minus {new_arm}"] = dict(
                gain=float(d.mean()), ci=np.quantile(d[draw].mean(1), [interval/2, 1-interval/2]).tolist())
        by_lead = {}
        for arm in ("state", "var"):
            by_lead[arm] = [float(np.mean([np.mean([r["old_crps"][arm][sum(r["valid"][:j])] for r in c if r["valid"][j]])
                                           for c in cells if any(r["valid"][j] for r in c)]))
                            for j in range(len(index))]
        by_lead["blocks"] = [float(np.mean([np.mean([r["crps"][sum(r["valid"][:j])] for r in c if r["valid"][j]])
                                            for c in cells if any(r["valid"][j] for r in c)]))
                             for j in range(len(index))]
        blocks_marginal = np.mean([np.mean([r["marginal"] for r in c], axis=0) for c in cells], axis=0).tolist()
        state_marginal = np.mean([np.mean([r["old_marginal"]["state"] for r in c], axis=0) for c in cells], axis=0).tolist()
        summary[track] = dict(windows=len([k for k in keys if k[0] == track]), scored=len(rs), clusters=len(groups),
                              means=dict(zip(names, matrix.mean(0).tolist())), paired=paired, interval=1.-interval,
                              crps_by_physical_lead=by_lead,
                              marginal_brier=dict(blocks=blocks_marginal, state=state_marginal))
    io.WRITE(SUMMARY, dict(tracks=summary, chunk=cfg["chunk"], raw=io.DIGEST(RAW), forecast=io.DIGEST(PRED)))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "forecast", "score"))
    globals()[parser.parse_args().stage]()


if __name__ == "__main__":
    main()
