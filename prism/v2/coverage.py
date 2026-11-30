"""P0 coverage: does the local data actually support each registered task?

Coverage is computed from measured inventory facts (frame rate, replica
duration, presence of hydrogens/dssp) — never from the task table's wishes.
A task whose required horizon exceeds the observed trajectory duration is
reported as ``horizon-limited`` rather than silently downgraded.
"""
from __future__ import annotations

from dataclasses import dataclass

from prism.v2.registry import TASKS, TaskRequirement


@dataclass(frozen=True)
class DatasetFacts:
    name: str
    present: bool
    n_systems: int = 0
    duration_ns: float | None = None      # per replica
    n_replicas: int | None = None
    has_hydrogens: bool | None = None
    has_dssp: bool | None = None
    note: str = ""
    duration_replica_counts: dict[float, int] | None = None


def _duration_ns(value) -> float | None:
    """Inventory may report one duration or a list of observed durations.

    Use the *shortest* when they differ: a task whose horizon exceeds the
    shortest replica is not covered by every system, and silently using the
    longest would overstate support.
    """
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        vals = [float(v) for v in value if v is not None]
        return min(vals) if vals else None
    return float(value)


def facts_from_inventory(atlas: dict, mdcath: dict) -> dict[str, DatasetFacts]:
    return {
        "ATLAS": DatasetFacts(
            "ATLAS", present=atlas.get("n_ok", 0) > 0,
            n_systems=atlas.get("n_ok", 0),
            duration_ns=_duration_ns(atlas.get("duration_ns_per_replica")),
            n_replicas=atlas.get("n_replicas"),
            has_hydrogens=atlas.get("has_hydrogens"),
            has_dssp=False,
            duration_replica_counts=atlas.get("duration_replica_counts"),
        ),
        "mdCATH": DatasetFacts(
            "mdCATH", present=mdcath.get("n_ok", 0) > 0,
            n_systems=mdcath.get("n_ok", 0),
            duration_ns=_duration_ns(mdcath.get("duration_ns_per_replica")),
            n_replicas=mdcath.get("n_replicas"),
            has_hydrogens=mdcath.get("has_hydrogens"),
            has_dssp=mdcath.get("has_dssp"),
            duration_replica_counts=mdcath.get("duration_replica_counts"),
        ),
        "FastFolding": DatasetFacts("FastFolding", present=False, note="not installed"),
    }


def evaluate_task(task: TaskRequirement, facts: dict[str, DatasetFacts]) -> dict:
    """Coverage = what the local data can actually evaluate.

    Horizon rule: a task is ``horizon-limited`` only when **no** present
    supporting dataset covers the declared upper horizon. When replica counts
    are known, report the number that reach that horizon before subtracting
    observed history. Older summaries without counts use the shortest span.
    """
    missing = [d for d in task.datasets if not facts.get(d, DatasetFacts(d, False)).present]
    support = []
    covering = 0
    unmeasured = False
    lo, hi = task.horizon_ns
    for name in task.datasets:
        ds = facts.get(name)
        if ds is None or not ds.present:
            continue
        if ds.duration_ns is None:
            support.append(f"{name}: duration unmeasured")
            unmeasured = True
            continue
        if ds.duration_replica_counts:
            eligible = sum(n for span, n in ds.duration_replica_counts.items() if float(span) >= hi)
            total = sum(ds.duration_replica_counts.values())
            covering += eligible > 0
            support.append(f"{name}: {eligible}/{total} replicas span >= {hi:g} ns (before history)")
        elif hi > ds.duration_ns:
            support.append(f"{name}: horizon {hi:g} ns > {ds.duration_ns:g} ns")
        else:
            covering += 1
            support.append(f"{name}: ok ({lo:g}-{hi:g} ns within {ds.duration_ns:g} ns)")
    needs_missing = []
    for need in task.needs:
        if need in {"hydrogens", "sidechain"}:
            if not any(f.has_hydrogens for f in facts.values() if f.present):
                needs_missing.append(need)
        elif need == "dssp":
            if not any(f.has_dssp for f in facts.values() if f.present):
                needs_missing.append(need)
        elif need == "reference":
            if not any(facts.get(d, DatasetFacts(d, False)).present for d in ("ATLAS", "mdCATH")):
                needs_missing.append(need)
    status = task.status
    if missing or needs_missing:
        status = "blocked"
    elif covering == 0 and not unmeasured:
        status = "horizon-limited"
    return {
        "task": task.id, "name": task.name, "declared_status": task.status,
        "coverage_status": status, "datasets": ",".join(task.datasets),
        "missing_datasets": ",".join(missing),
        "data_support": "; ".join(support),
        "missing_features": ",".join(needs_missing),
        "evaluator": task.evaluator,
        "horizon_ns": f"{task.horizon_ns[0]:g}-{task.horizon_ns[1]:g}",
        "notes": task.notes,
    }


def table(facts: dict[str, DatasetFacts]) -> list[dict]:
    return [evaluate_task(t, facts) for t in TASKS]