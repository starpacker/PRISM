"""Audit native subgroup path fidelity after the Q3 primary score is sealed."""

from pathlib import Path

import numpy as np

from prism.v3.q3_contact_partition import concentration
from scripts import v3_rollout_q3_contact_partition as run


RAW = run.DEST / "physical_scores.json.gz"
SUMMARY = run.DEST / "physical_summary.json"


def statistics(total, subgroup, edges, selected):
    q = total / edges
    g = concentration(total, subgroup, edges, selected)
    step = np.diff(g, axis=-1)
    return np.array([
        np.mean(subgroup / selected),
        np.mean((total - subgroup) / (edges - selected)),
        np.sqrt(np.mean(np.var(g, axis=-1))),
        np.mean(np.abs(step)),
        np.mean(step * np.diff(q, axis=-1)),
        np.mean((subgroup == 0) | (subgroup == selected)),
    ])


def audit():
    cfg = run.registered()
    seal = run.load_seal()
    trace_seal = run.q3.base.read(run.TRACES)
    run.q3.committed(run.SUMMARY, run.RAW, run.AUDIT, *(run.data_path(i) for i in range(5)))
    if any(run.DIGEST(Path(p)) != h for p, h in trace_seal["files"].items()):
        raise ValueError("native Q3 subgroup trace lineage changed")
    prefix = run.READZ(run.PREFIX)
    rows = []
    for fold in seal["folds"]:
        traces = run.READZ(run.data_path(fold["index"]))
        with np.load(fold["forecasts"]) as file:
            total, group = file["total"], file["subgroup"]
            for index, (cluster, task) in enumerate(fold["refs"]):
                native = traces[cluster][task]
                packet = prefix[cluster][task]
                grid = np.asarray(packet["origins"])[:, None] + np.arange(1, cfg["horizon"] + 1)
                true_q = np.asarray(native["total"])[grid]
                q_shape = true_q.shape
                args = packet["edges"], packet["selected"]
                for j, arm in enumerate((*run.GROUPS, "no_feedback")):
                    role = f'{fold["role"]}/native' if arm == "no_feedback" else arm
                    true_g = np.asarray(native["groups"][role])[grid]
                    predicted_q = total[index, :, run.ARMS.index(arm)].astype(float)
                    predicted_g = group[index, :, j].astype(float)
                    if predicted_q.shape[1::2] != q_shape or true_g.shape != q_shape:
                        raise ValueError("Q3 component audit lost native window support")
                    rows.append(dict(cluster=cluster, task=task, arm=arm, windows=len(grid),
                        native=statistics(true_q, true_g, *args).tolist(),
                        generated=statistics(predicted_q, predicted_g, *args).tolist()))
    metrics = ("subgroup_contact_fraction", "complement_contact_fraction", "rms_within_path_concentration_sd",
               "mean_abs_concentration_step", "mean_concentration_step_times_target_step", "subgroup_boundary_fraction")
    result = {}
    for arm in (*run.GROUPS, "no_feedback"):
        part = [r for r in rows if r["arm"] == arm]
        if len(part) != 240:
            raise ValueError("Q3 component diagnostic requires the original full denominator")
        result[arm] = {k: dict(zip(metrics, run.q3.support.equal_clusters((r["cluster"], r[k]) for r in part).mean(0),
                                  strict=True)) for k in ("native", "generated")}
    run.q3.seal(RAW, rows)
    run.WRITE(SUMMARY, dict(predictions=run.DIGEST(run.PRED), primary_score=run.DIGEST(run.SUMMARY),
        native_traces=run.DIGEST(run.TRACES), raw=run.DIGEST(RAW), windows=3360,
        scope="Retrospective native physical-path diagnostic after primary scoring. No fitted state or selection changes.",
        result=result))


if __name__ == "__main__":
    audit()
