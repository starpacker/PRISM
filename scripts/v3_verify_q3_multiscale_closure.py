"""Replay the frozen Q3 closure run using canonical JSON window keys."""

import json
from pathlib import Path

import joblib
import numpy as np

from prism.v3.q3_closure import predict_probe
from scripts import v3_q3_multiscale_closure as run


def verify():
    cfg, _, _ = run.registered()
    predictions = run.checked_predictions()
    run.q3.committed(run.LABELS, run.RAW, run.SUMMARY)
    training, prefix = [run.readz(p)["rows"] for p in (run.TRAIN, run.PREFIX)]
    replayed = 0
    for layout in run.LAYOUTS:
        keys, _, _, held = run.inputs(cfg, layout, training, prefix)
        if [list(k) for k in keys] != predictions["keys"][layout]:
            raise ValueError("sealed forecasts and projection keys differ")
        for row in (m for m in predictions["models"] if m["layout"] == layout):
            fitted = joblib.load(row["model"])
            for arm, saved in row["predictions"].items():
                mean, spread = predict_probe(fitted[arm], held[arm])
                if not np.array_equal(mean, saved["mean"]) or not np.array_equal(spread, saved["spread"]):
                    raise ValueError("Q3 closure forecast predictions did not replay")
                replayed += len(mean)
    raw = run.losses(cfg, predictions, run.readz(run.LABELS))
    # Stored JSON maps each tuple-valued window identity to an array.
    canonical_raw = json.loads(json.dumps(raw, allow_nan=False))
    recorded = run.q3.base.read(run.SUMMARY)
    if canonical_raw != run.readz(run.RAW) or run.summary(cfg, raw) != recorded["result"]:
        raise ValueError("Q3 closure scores did not replay")
    if predictions["known_driver"] != run.synthetic(cfg) or recorded["known_driver"] != predictions["known_driver"]:
        raise ValueError("Q3 closure known-driver results did not replay")
    run.write(run.AUDIT, dict(exact=True, joint_forecasts=replayed, models=len(predictions["models"]),
                             dev_windows=cfg["windows"]["development"], verifier_source=run.digest(Path(__file__)),
                             resolution="Compare stored rows after canonicalizing in-memory tuple keys as JSON arrays."))


if __name__ == "__main__":
    verify()
