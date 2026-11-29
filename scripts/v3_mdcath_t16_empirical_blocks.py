"""Select the donor chunk length for T16 empirical physical blocks on calibration windows only."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from prism.v3 import t16_dual_critics as kernel
from prism.v3 import t16_empirical_blocks as blocks
from scripts import v3_mdcath_t16_dual_critics as critics
from scripts import v3_mdcath_t16_expansion as expansion


io = critics.io
DEST = critics.DEST.with_name("mdcath_v3_t16_empirical_blocks_v1")
CONFIG, FIT = DEST / "config.json", DEST / "chunk_selection.json"
CHUNKS = (1, 5, 20)


def freeze():
    if CONFIG.exists():
        raise FileExistsError(CONFIG)
    cfg, _, _ = critics.registered()
    sources = (Path(__file__), Path(blocks.__file__), Path(kernel.__file__), critics.CONFIG, critics.PREFIX, critics.FIT)
    io.committed(critics.CONFIG, critics.PREFIX, critics.FIT)
    io.WRITE(CONFIG, dict(
        commit=io.support.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): io.DIGEST(p) for p in sources},
        max_block=20, stride=3, neighbours=12, relaxation=8., chunks=list(CHUNKS), draws=32, seed=cfg["seeds"][0],
        physical_leads=cfg["physical_leads"], horizon=cfg["horizon"],
        rolling_state_bytes=72, donor_index_and_phase_bytes=8,
        donors="fit-group trajectories of the frozen T16 expansion only; the query sequence group is excluded",
        selection="Chunk length minimises calibration cluster-average multi-horizon physical CRPS. Unseen and "
                  "replica4 windows are not read in this stage. Ties go to the shorter chunk.",
        status="Selection stage only. Sealed development forecasts and the old-kernel comparison are NOT_RUN."))


def registered():
    cfg = json.loads(CONFIG.read_bytes())
    if any(io.DIGEST(Path(p)) != d for p, d in cfg["sources"].items()):
        raise ValueError("frozen T16 empirical-block sources changed")
    return cfg


def fit_traces(base):
    doc = io.READZ(expansion.TRAIN)
    return [(np.asarray(r["values"]), critics.static_vectors(p["reference"]), r["cluster"])
            for p in doc["rows"] for r in p["trajectories"] if r["track"] == "fit" and r["failure"] is None]


def select():
    cfg = registered()
    base, _, _ = critics.registered()
    prefix = io.READZ(critics.PREFIX)["rows"]
    calibration = [r for r in prefix if r["track"] == "calibration"]
    native = critics.values_by_trajectory(io.READZ(expansion.TRAIN))
    start = perf_counter()
    bank = blocks.build_bank(fit_traces(base), max_block=cfg["max_block"], stride=cfg["stride"])
    model = blocks.EmpiricalBlocks(bank)
    build_s = perf_counter() - start
    state, static, origins, capacity = critics.preparation(calibration)
    groups = [r["cluster"] for r in calibration]
    follow = [native[critics.identity(r)[:-1]][r["origin"]+1:r["origin"]+cfg["horizon"]+1] for r in calibration]
    leads = np.asarray(cfg["physical_leads"]) - 1
    uniforms = np.random.default_rng(cfg["seed"]).random((len(calibration), cfg["draws"], cfg["horizon"]))
    result = {}
    for chunk in cfg["chunks"]:
        start = perf_counter()
        paths = model.rollout(state, static, origins, capacity, groups, uniforms, block=chunk,
                              neighbours=cfg["neighbours"], relaxation=cfg["relaxation"])
        infer_s = perf_counter() - start
        risk = []
        for q, y in zip(paths, follow, strict=True):
            usable = leads[leads < len(y)]
            risk.append(float(critics.crps(q[:, usable], y[usable]).mean()) if len(usable) else None)
        result[str(chunk)] = dict(crps=critics.cluster_average(calibration, risk), inference_s=infer_s)
    chosen = min(result, key=lambda k: (result[k]["crps"], int(k)))
    io.seal(FIT, dict(config=io.DIGEST(CONFIG), chosen_chunk=int(chosen), calibration=result,
                      windows=len(calibration), clusters=len({r["cluster"] for r in calibration}),
                      bank_anchors=int(len(bank["index"])), bank_groups=int(len(bank["names"])),
                      bank_values_bytes=int(bank["values"].nbytes), bank_build_s=build_s))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "select"))
    globals()[parser.parse_args().stage]()


if __name__ == "__main__":
    main()
