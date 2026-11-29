"""Replay the established Q3 specialist with two integer counts and two EMAs."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from prism.v3 import q3_compact_control as compact
from scripts import v3_screen_q3_local_patches as local
from scripts import v3_transfer_q3_partition_memory as transfer


q3, memory, READZ, WRITE, DIGEST = local.q3, local.memory, local.READZ, local.WRITE, local.DIGEST
DEST = local.DEST.with_name("atlas_v3_q3_compact_control_v1")
CONFIG, AUDIT = (DEST / n for n in ("config.json", "audit.json"))


def freeze():
    local.config()
    transfer.registered()
    r1 = local.checked()
    files = (Path(__file__), Path(compact.__file__), local.PRED, local.PREFIX, transfer.CONFIG, transfer.FIT,
             transfer.PREFIX, transfer.FORECAST, transfer.PATHS, transfer.RAW,
             *(Path(f[k]) for f in r1["folds"] for k in ("model", "paths")))
    WRITE(CONFIG, dict(commit=q3.support.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): DIGEST(p) for p in files},
        bytes=20, protocol="Replay original held R1 specialists and original development fixed boundary. "
                           "No fitting, selection, coordinate reads or task label use. R1 uses the exact "
                           "two archived specialist role snapshots, and development uses the established "
                           "boundary specialist and the original stochastic innovations. Require integer "
                           "count and subgroup path equality for every registered sample."))


def run_cfg():
    cfg = q3.base.read(CONFIG)
    if any(DIGEST(Path(p)) != h for p, h in cfg["sources"].items()):
        raise ValueError("Q3 compact replay source changed after freeze")
    return cfg


def verify_r1(job):
    cfg, f, prefix = job
    tick = perf_counter()
    fitted = READZ(Path(f["model"]))["specialist"]
    count = 0
    with np.load(f["paths"]) as file:
        targets, groups = file["total"][:, :, 0], file["group"][:, :, 0]
    for i, (cluster, name) in enumerate(f["refs"]):
        row = prefix[cluster][name]
        for s, seed in enumerate(cfg["seeds"]):
            noise = memory.prior.innovations(cfg, cluster, name, seed, len(row["origins"]))
            for j, layout in enumerate(("boundary", "toggling")):
                a, b, _ = compact.rollout(fitted[layout], row["total"], row["groups"][layout],
                                          row["edges"], row["selected"], noise)
                if not np.array_equal(a, targets[i, s, j]) or not np.array_equal(b, groups[i, s, j]):
                    raise ValueError("20-byte Q3 R1 replay diverged")
                count += a.size + b.size
    return dict(fold=f["index"], queries=len(f["refs"]), components=count, seconds=perf_counter()-tick)


def verify_dev(job):
    cfg, model, row, totals, groups = job
    tick = perf_counter()
    count = 0
    for i, (name, packet) in enumerate(sorted(row["queries"].items())):
        for j, seed in enumerate(cfg["seeds"]):
            key = (*row["identity"], name, seed)
            shape = len(packet["origins"]), cfg["draws"], cfg["horizon"]
            a = np.random.default_rng(q3.paired.seed_for(*key)).standard_normal(shape)
            b = np.random.default_rng(q3.paired.seed_for(*key, "subgroup-innovation")).standard_normal(shape)
            target, part, _ = compact.rollout(model, packet["total"], packet["groups"][transfer.NATIVE],
                packet["edges"], packet["selected"], np.stack((a, b), axis=-1))
            if not np.array_equal(target, totals[i, j]) or not np.array_equal(part, groups[i, j]):
                raise ValueError("20-byte Q3 development replay diverged")
            count += target.size + part.size
    return row["identity"][0], count, perf_counter()-tick


def audit(workers):
    run_cfg()
    q3.committed(CONFIG)
    cfg_r1 = local.config()
    folds = local.checked()["folds"]
    prefix = READZ(local.PREFIX)["rows"]
    cfg_dev = transfer.registered()
    forecasts = q3.base.read(transfer.FORECAST)
    source = READZ(transfer.PREFIX)["rows"]
    if forecasts["identities"] != [r["identity"] for r in source]:
        raise ValueError("compact replay received the wrong included dev protocols")
    model = q3.base.read(transfer.FIT)["models"][transfer.NATIVE]
    tick = perf_counter()
    with np.load(transfer.PATHS) as archive:
        arm = transfer.NEW.index("split_memory")
        totals, groups = archive["total"][:, :, :, arm], archive["subgroup"][:, :, :, arm]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        r1 = list(pool.map(verify_r1, ((cfg_r1, f, prefix) for f in folds)))
        results = list(pool.map(verify_dev, ((cfg_dev, model, r, a, b) for r, a, b in zip(source, totals, groups, strict=True))))
    counts = {track: dict(trajectories=sum(k == track for k, _, _ in results),
                         exact_components=sum(n for k, n, _ in results if k == track))
              for track in cfg_dev["tracks"]}
    if any(counts[k]["trajectories"] != cfg_dev["tracks"][k] for k in counts) or sum(r["queries"] for r in r1) != 240:
        raise ValueError("compact Q3 audit denominator changed")
    WRITE(AUDIT, dict(exact=True, config=DIGEST(CONFIG), state_bytes=20, r1=r1, development=counts,
                      development_worker_s=sum(s for _, _, s in results), wall_s=perf_counter()-tick))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "audit"))
    cli.add_argument("--workers", type=int, default=12)
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        audit(args.workers)
