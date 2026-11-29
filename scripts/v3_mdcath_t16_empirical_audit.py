"""Replay the sealed T16 empirical-block forecasts and score marginal first-passage calibration."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from prism.v3 import task_admission as ta
from scripts import v3_mdcath_t16_dual_critics as critics
from scripts import v3_mdcath_t16_empirical_blocks as select
from scripts import v3_mdcath_t16_empirical_forecast as fc
from scripts import v3_mdcath_t16_expansion as expansion


io = critics.io
CONFIG, AUDIT, CALIBRATION = (select.DEST / n for n in ("audit_config.json", "audit.json", "marginal_calibration.json"))
COMPONENTS = ("contacts", "radius", "structure")


def freeze():
    if CONFIG.exists():
        raise FileExistsError(CONFIG)
    sources = (Path(__file__), fc.PRED, fc.CONFIG, critics.PRED, expansion.LABELS)
    io.committed(fc.PRED, fc.CONFIG, critics.PRED, expansion.LABELS)
    io.WRITE(CONFIG, dict(
        commit=io.support.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): io.DIGEST(p) for p in sources},
        leads=[20, 50, 96], band=0.05, band_status="provisional, proposed by the analyst, not yet confirmed by the user",
        rule="At each lead the cluster-equal mean predicted marginal CDF of a component is compared with the observed "
             "cumulative onset rate among windows whose onset status is known at that lead (event at or before the lead, "
             "or identifiable through at least the lead). A cell is calibrated when the absolute gap is at most the band. "
             "A cell with fewer than 10 known windows is reported as INSUFFICIENT.",
        min_known=10, bootstrap=ta.Contract().digest()))


def registered():
    cfg = json.loads(CONFIG.read_bytes())
    if any(io.DIGEST(Path(p)) != d for p, d in cfg["sources"].items()):
        raise ValueError("frozen T16 audit sources changed")
    return cfg


def replay():
    fcfg = fc.registered()
    sel = select.registered()
    sealed = io.READZ(fc.PRED)
    import numpy as np
    from prism.v3 import t16_empirical_blocks as blocks
    rows = [r for r in io.READZ(critics.PREFIX)["rows"] if r["track"] in fc.TRACKS]
    bank = blocks.build_bank(select.fit_traces(None), max_block=sel["max_block"], stride=sel["stride"])
    model = blocks.EmpiricalBlocks(bank)
    state, static, origins, capacity = critics.preparation(rows)
    groups = [r["cluster"] for r in rows]
    exact = []
    for seed, saved in zip(fcfg["seeds"], sealed["physical"], strict=True):
        u = np.random.default_rng(seed).random((len(rows), fcfg["draws"], fcfg["horizon"]))
        paths = model.rollout(state, static, origins, capacity, groups, u, block=fcfg["chunk"],
                              neighbours=sel["neighbours"], relaxation=sel["relaxation"])
        from hashlib import sha256
        exact.append([sha256(p.tobytes()).hexdigest() for p in paths] == saved["sha256"])
    io.WRITE(AUDIT, dict(exact=bool(all(exact)), seeds_matching=exact, windows=len(rows), config=io.DIGEST(CONFIG)))


def calibration():
    cfg = registered()
    labels = {critics.identity(r): r for r in io.READZ(expansion.LABELS)["rows"]
              if r["horizon"] == 100 and r["eligible"] and r["track"] in fc.TRACKS}
    sealed = io.READZ(fc.PRED)
    old = io.READZ(critics.PRED)
    keys = [tuple(k) for k in sealed["keys"]]
    if keys != [tuple(k) for k in old["keys"]]:
        raise ValueError("T16 forecast keys differ between arms")
    arms = dict(blocks=np.mean([s["marginal"] for s in sealed["physical"]], axis=0),
                state=np.mean([s["state"]["marginal"] for s in old["physical"]], axis=0))
    contract = ta.Contract()
    out = {}
    for track in fc.TRACKS:
        for j, name in enumerate(COMPONENTS):
            for lead in cfg["leads"]:
                known, observed, cluster = [], [], []
                for i, key in enumerate(keys):
                    if key[0] != track:
                        continue
                    row = labels[key]
                    onset = row["components"][j]
                    cap = row["identifiable_through"]
                    if onset is not None and onset <= lead:
                        known.append(i); observed.append(1.)
                    elif cap >= lead:
                        known.append(i); observed.append(0.)
                    else:
                        continue
                    cluster.append(key[2])
                cell = dict(known=len(known), clusters=len(set(cluster)))
                if len(known) < cfg["min_known"]:
                    cell["status"] = "INSUFFICIENT"
                    out[f"{track}/{name}/{lead}"] = cell
                    continue
                observed = np.asarray(observed)
                for arm, cdf in arms.items():
                    predicted = cdf[known, j, lead - 1]
                    gap = predicted - observed
                    mean, low, high, _ = ta.cluster_interval(gap, np.asarray(cluster), contract)
                    cell[arm] = dict(predicted=float(ta.cluster_means(predicted, np.asarray(cluster))[1].mean()),
                                     observed=float(ta.cluster_means(observed, np.asarray(cluster))[1].mean()),
                                     gap=mean, low=low, high=high, calibrated=bool(abs(mean) <= cfg["band"]))
                cell["status"] = "MEASURED"
                out[f"{track}/{name}/{lead}"] = cell
    measured = [c for c in out.values() if c["status"] == "MEASURED"]
    summary = {arm: dict(cells=len(measured), calibrated=sum(c[arm]["calibrated"] for c in measured),
                         overpredicted=sum(c[arm]["gap"] > cfg["band"] for c in measured),
                         underpredicted=sum(c[arm]["gap"] < -cfg["band"] for c in measured)) for arm in arms}
    io.WRITE(CALIBRATION, dict(cells=out, summary=summary, band=cfg["band"], band_status=cfg["band_status"]))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "replay", "calibration"))
    globals()[parser.parse_args().stage]()


if __name__ == "__main__":
    main()
