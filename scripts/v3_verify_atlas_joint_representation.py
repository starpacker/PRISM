"""Independently replay the frozen native joint-context experiment."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

from prism.v2.deployment import _node_document
from prism.v2.operators import parse_node
from prism.v3.joint_representation import dependence_basis
from scripts import v3_audit_atlas_joint_representation as audit


def replay_programs(archived):
    """Restore tuple-valued selector fields used by the in-memory DSL."""
    return {role: {arm: item | {"program": _node_document(parse_node(item["program"]))}
                   for arm, item in pair.items()} for role, pair in archived.items()}


def verify(workers):
    cfg, sealed = audit.registered(), audit.base.read(audit.DEST / "seal.json")
    score = audit.READZ(audit.DEST / "scores.json.gz")
    scores = {tuple(row["key"]): row for row in score}
    packed = {row["cluster"]: row for fold in range(audit.FOLDS) for row in audit.records("prefix", fold)}
    cases = audit.base.frozen()["train"]
    jobs = ((cfg, case, replay_programs(packed[case["cluster"]]["programs"])) for case in cases)
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for record in pool.map(audit.prefix_case, jobs):
            expected = packed[record["cluster"]]
            projected = json.loads(json.dumps(record, allow_nan=False))
            if any(projected[key] != expected[key] for key in expected if key != "seconds"):
                raise ValueError(f"native prefix replay failed for {record['cluster']}")
    count = 0
    for record in sealed["folds"]:
        forecast = Path(record["forecast"])
        model = audit.DEST / "models" / Path(record["model"]).name
        if audit.DIGEST(model) != record["model_sha256"] or audit.DIGEST(forecast) != record["forecast_sha256"]:
            raise ValueError("archived model or forecast hash changed")
        snapshot = joblib.load(model)
        if snapshot["config"] != audit.DIGEST(audit.CONFIG) or snapshot["chosen"] != record["chosen"]:
            raise ValueError("model snapshot does not match its registered fold")
        prefixes = audit.assemble(audit.records("prefix", record["fold"]))
        ids = [key for key, keep in zip(prefixes["ids"], prefixes["native"], strict=True) if keep]
        if ids != list(map(tuple, record["ids"])):
            raise ValueError("fold forecast identities changed")
        predicted = audit.forecast(snapshot, prefixes, cfg)
        with np.load(forecast) as expected:
            if any(not np.array_equal(arr, expected[arm]) for arm, arr in predicted.items()):
                raise ValueError("saved weights did not exactly replay the sealed forecasts")
        rows = [scores.pop(key) for key in ids]
        margins = {name: predicted[name] for name in audit.MARGINS}
        base, bounds = dependence_basis(margins["target_h3"])
        labels = audit.onset_cdf([row["onsets"] for row in rows], cfg["leads"])
        joint = labels.all(axis=1)
        for arm in audit.MARGINS + audit.COUPLINGS:
            if arm in audit.COUPLINGS:
                value = predicted[arm]
                if np.any(value < base+bounds[..., 1]-1e-12) or np.any(value > base+bounds[..., 0]+1e-12):
                    raise ValueError("joint probability violates its fixed marginal bounds")
            else:
                value = margins[arm].prod(axis=1)
                np.testing.assert_array_equal(np.mean((margins[arm]-labels)**2, axis=-1),
                                              [row["leaf_brier"][arm] for row in rows])
            np.testing.assert_array_equal(np.mean((value-joint)**2, axis=1), [row["brier"][arm] for row in rows])
        count += len(rows)
    if scores or count != 1547:
        raise ValueError("forecast or scoring coverage changed")
    audit.WRITE(audit.DEST / "audit.json", dict(config_sha256=audit.DIGEST(audit.CONFIG),
        seal_sha256=audit.DIGEST(audit.DEST / "seal.json"), verifier_sha256=audit.DIGEST(Path(__file__)),
        native_prefix_trajectories=len(cases), replayed_windows=count, replayed_joint_arms=len(audit.MARGINS + audit.COUPLINGS),
        replayed_leaf_arms=len(audit.MARGINS), exact=True, wall_seconds=perf_counter()-started))
    print(f"exact prefix, forecast and Brier replay for {count} original windows", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    verify(parser.parse_args().workers)
