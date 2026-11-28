"""Task DSL: describe the scientific question, never the answer.

The DSL has three layers (design v2.0 §2):

* ``observable``  — an executable scalar program from :mod:`prism.v2.operators`
* ``prediction``  — path / threshold hit / first passage / occupancy / transition
* ``constraints`` — condition, budget and observation protocol

Parsing is purely static: it validates types, units and budgets and returns an
immutable, hashed :class:`TaskSpec`.  Labels are computed separately and
independently in :mod:`prism.v2.labels` from real trajectory frames.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
from typing import Any

import yaml

from prism.v2.operators import MappingSpec, Node, parse_node

PREDICTION_TYPES = {"path", "threshold", "first_passage", "occupancy", "transition"}
DIRECTIONS = {"above", "below"}


@dataclass(frozen=True)
class Prediction:
    type: str
    horizon_ns: float
    threshold: float | None = None
    direction: str | None = None
    dwell_ns: float = 0.0
    unit: str = "dimensionless"

    def __post_init__(self):
        if self.type not in PREDICTION_TYPES:
            raise ValueError(f"unknown prediction type {self.type!r}")
        if not self.horizon_ns > 0:
            raise ValueError("horizon_ns must be positive")
        if self.type != "path":
            if self.threshold is None or self.direction is None:
                raise ValueError(f"{self.type} needs threshold and direction")
            if self.direction not in DIRECTIONS:
                raise ValueError(f"direction must be one of {DIRECTIONS}")
        if self.dwell_ns < 0:
            raise ValueError("dwell_ns must be non-negative")
        if self.type == "first_passage" and self.dwell_ns == 0:
            raise ValueError("first_passage requires a positive dwell for stability")

    @property
    def state_above(self):
        return self.direction == "above"


@dataclass(frozen=True)
class Condition:
    temperature_k: float | None = None
    extra: tuple[tuple[str, float], ...] = ()

    def __post_init__(self):
        if self.temperature_k is not None and self.temperature_k <= 0:
            raise ValueError("temperature must be positive")


@dataclass(frozen=True)
class Budget:
    max_dim: int = 8
    max_history_ns: float = 2.0
    max_program_nodes: int = 32

    def __post_init__(self):
        if self.max_dim < 1 or self.max_history_ns <= 0 or self.max_program_nodes < 1:
            raise ValueError("budget fields must be positive")

    def allows(self, mapping: MappingSpec, history_ns: float) -> bool:
        return (mapping.dim <= self.max_dim
                and history_ns <= self.max_history_ns + 1e-12
                and mapping.n_nodes <= self.max_program_nodes)


@dataclass(frozen=True)
class Protocol:
    observed_history_ns: float = 2.0
    stride_ns: float = 0.1

    def __post_init__(self):
        if self.observed_history_ns < 0 or self.stride_ns <= 0:
            raise ValueError("protocol durations must be non-negative/positive")

    @property
    def history_frames(self):
        """Number of frames needed to cover the observed history."""
        return max(1, int(round(self.observed_history_ns / self.stride_ns)) + 1)


@dataclass(frozen=True)
class TaskSpec:
    id: str
    observable: Node
    prediction: Prediction
    condition: Condition
    budget: Budget
    protocol: Protocol
    name: str = ""
    schema: str = "prism-v2"
    raw: dict = field(default_factory=dict, compare=False)

    def __post_init__(self):
        if self.observable.out_type != "scalar":
            raise ValueError("task observable must be a scalar program")
        if not self.id:
            raise ValueError("task id is required")
        if self.prediction.unit != self.observable.unit:
            raise ValueError(
                f"prediction unit {self.prediction.unit!r} disagrees with observable "
                f"unit {self.observable.unit!r}")
        if self.observable.n_nodes > self.budget.max_program_nodes:
            raise ValueError("observable exceeds max_program_nodes")

    @property
    def hash(self):
        payload = json.dumps(_canonical_raw(self.raw), sort_keys=True, separators=(",", ":"))
        return sha256(payload.encode()).hexdigest()

    @property
    def horizon_frames(self):
        return max(1, int(round(self.prediction.horizon_ns / self.protocol.stride_ns)))

    @property
    def dwell_frames(self):
        return max(1, int(round(self.prediction.dwell_ns / self.protocol.stride_ns))
                   if self.prediction.dwell_ns > 0 else 1)


def parse_task(data: str | dict, *, task_id: str | None = None) -> TaskSpec:
    """Parse YAML/JSON text or a dict into a validated :class:`TaskSpec`."""
    if isinstance(data, str):
        raw = yaml.safe_load(data)
    elif isinstance(data, dict):
        raw = json.loads(json.dumps(data))
    else:
        raise TypeError("task DSL must be YAML text or a dict")
    if not isinstance(raw, dict):
        raise ValueError("task DSL must be a mapping")
    if "task" in raw:
        raw = raw["task"]
    required = {"observable", "prediction"}
    missing = required - set(raw)
    if missing:
        raise ValueError(f"task is missing {sorted(missing)}")
    prediction = _parse_prediction(raw["prediction"])
    observable = parse_node(raw["observable"])
    if observable.unit != prediction.unit:
        raise ValueError(f"network declared unit {prediction.unit!r} does not match "
                         f"observable unit {observable.unit!r}")
    budget = Budget(**_pick(raw.get("budget", {}),
                            "max_dim", "max_history_ns", "max_program_nodes"))
    protocol = Protocol(**_pick(raw.get("protocol", {}),
                                "observed_history_ns", "stride_ns"))
    condition = _parse_condition(raw.get("condition", {}))
    return TaskSpec(
        id=task_id or raw.get("id") or "task",
        name=raw.get("name", ""),
        observable=observable,
        prediction=prediction,
        condition=condition,
        budget=budget,
        protocol=protocol,
        raw=raw,
    )


def _parse_prediction(raw: dict) -> Prediction:
    if not isinstance(raw, dict):
        raise ValueError("prediction must be a mapping")
    return Prediction(
        type=raw.get("type", "path"),
        horizon_ns=float(raw.get("horizon_ns", 5.0)),
        threshold=None if raw.get("threshold") is None else float(raw["threshold"]),
        direction=raw.get("direction"),
        dwell_ns=float(raw.get("dwell_ns", 0.0)),
        unit=raw.get("unit", "dimensionless"),
    )


def _parse_condition(raw: dict) -> Condition:
    if not isinstance(raw, dict):
        raise ValueError("condition must be a mapping")
    known = {"temperature_K"}
    extra = []
    for key, value in raw.items():
        if key in known:
            continue
        if not isinstance(value, (int, float)):
            raise ValueError(f"condition field {key!r} must be numeric")
        extra.append((key, float(value)))
    return Condition(temperature_k=None if raw.get("temperature_K") is None
                     else float(raw["temperature_K"]), extra=tuple(sorted(extra)))


def _pick(raw: dict, *keys):
    return {k: raw[k] for k in keys if k in raw}


def _canonical_raw(raw: Any) -> Any:
    if isinstance(raw, dict):
        return {k: _canonical_raw(v) for k, v in sorted(raw.items())}
    if isinstance(raw, list):
        return [_canonical_raw(v) for v in raw]
    if isinstance(raw, float) and raw.is_integer():
        return int(raw)
    return raw