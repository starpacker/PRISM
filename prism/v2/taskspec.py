"""Task DSL: describe the scientific question, never the answer.

The DSL has three layers (design v2.0 §2):

* ``observable``  — an executable scalar program from :mod:`prism.v2.operators`
* ``prediction``  — scalar predictions or a tree combining passage events
* ``constraints`` — condition, budget and observation protocol

Parsing is purely static: it validates types, units and budgets and returns an
immutable, hashed :class:`TaskSpec`.  Labels are computed separately and
independently in :mod:`prism.v2.labels` from real trajectory frames.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
from math import isclose, isfinite, pi
from typing import Any, ClassVar

import numpy as np
import yaml

from prism.v2.operators import MappingSpec, Node, parse_node

PREDICTION_TYPES = {"path", "threshold", "first_passage", "circular_first_passage", "occupancy", "transition"}
DIRECTIONS = {"above", "below"}
PASSAGE_TYPES = {"first_passage", "circular_first_passage"}


@dataclass(frozen=True)
class CircularCores:
    """Disjoint closed arcs on a circle, indexed in their declared order."""

    centers_rad: tuple[float, ...]
    half_width_rad: float
    initial_dwell_frames: int

    def __post_init__(self):
        centers = tuple(map(float, self.centers_rad))
        if len(centers) < 2 or not all(map(isfinite, centers)):
            raise ValueError("at least two finite circular centers are required")
        if not isfinite(self.half_width_rad) or self.half_width_rad <= 0:
            raise ValueError("circular core half-width must be positive and finite")
        if type(self.initial_dwell_frames) is not int or self.initial_dwell_frames < 1:
            raise ValueError("initial_dwell_frames must be a positive integer")
        for j, center in enumerate(centers):
            if any(abs((v-center+pi) % (2*pi)-pi) <= 2*(self.half_width_rad+1e-12) for v in centers[:j]):
                raise ValueError("circular cores must be disjoint, including their boundaries")
        object.__setattr__(self, "centers_rad", centers)

    def classify(self, radians):
        values = np.asarray(radians)
        if values.dtype.kind not in "ifu" or not np.isfinite(values).all():
            raise ValueError("circular observable must contain finite real radians")
        delta = np.abs((values[..., None] - self.centers_rad + pi) % (2*pi) - pi)
        return np.where(delta.min(axis=-1) <= self.half_width_rad + 1e-12, delta.argmin(axis=-1), -1)


@dataclass(frozen=True)
class Prediction:
    type: str
    horizon_ns: float
    threshold: float | None = None
    direction: str | None = None
    dwell_ns: float = 0.0
    unit: str = "dimensionless"
    circular_cores: CircularCores | None = None

    def __post_init__(self):
        if self.type not in PREDICTION_TYPES:
            raise ValueError(f"unknown prediction type {self.type!r}")
        if not self.horizon_ns > 0:
            raise ValueError("horizon_ns must be positive")
        if self.type == "circular_first_passage":
            if (not isinstance(self.circular_cores, CircularCores) or self.unit != "rad"
                    or self.threshold is not None or self.direction is not None
                    or not 0 < self.dwell_ns <= self.horizon_ns):
                raise ValueError("circular first passage requires radian cores and a positive dwell within its horizon")
        elif self.circular_cores is not None:
            raise ValueError("circular cores require circular_first_passage")
        elif self.type != "path":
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
        if self.max_dim < 1 or self.max_history_ns < 0 or self.max_program_nodes < 1:
            raise ValueError("dimension and program budgets must be positive and the history limit nonnegative")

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
        if self.prediction.type == "circular_first_passage":
            for ns in (self.protocol.observed_history_ns, self.prediction.dwell_ns, self.prediction.horizon_ns):
                frames = ns / self.protocol.stride_ns
                if not isfinite(frames) or not isclose(frames, round(frames), rel_tol=0., abs_tol=1e-9):
                    raise ValueError("circular event durations must align with the observation grid")
            if self.prediction.circular_cores.initial_dwell_frames > self.protocol.history_frames:
                raise ValueError("circular initial dwell exceeds the observation prefix")

    @property
    def hash(self):
        return _task_hash(self.raw)

    @property
    def leaves(self):
        return (self,)

    @property
    def horizon_frames(self):
        return max(1, int(round(self.prediction.horizon_ns / self.protocol.stride_ns)))

    @property
    def dwell_frames(self):
        return max(1, int(round(self.prediction.dwell_ns / self.protocol.stride_ns))
                   if self.prediction.dwell_ns > 0 else 1)


@dataclass(frozen=True)
class ConjunctivePrediction:
    """All child passages must occur, with onset at the latest child onset."""

    type: ClassVar[str] = "and"
    children: tuple[TaskSpec | CompoundTaskSpec, ...]

    @property
    def horizon_ns(self):
        return self.children[0].prediction.horizon_ns


@dataclass(frozen=True)
class CompoundTaskSpec:
    id: str
    prediction: ConjunctivePrediction
    condition: Condition
    budget: Budget
    protocol: Protocol
    name: str = ""
    schema: str = "prism-v2"
    raw: dict = field(default_factory=dict, compare=False)

    def __post_init__(self):
        if not self.id or len(self.prediction.children) < 2:
            raise ValueError("a named conjunction needs at least two children")
        for leaf in self.leaves:
            if leaf.protocol != self.protocol or leaf.condition != self.condition or leaf.budget != self.budget:
                raise ValueError("conjunction children must share the parent protocol, condition and budget")
            if leaf.prediction.type not in PASSAGE_TYPES or leaf.dwell_frames > leaf.horizon_frames:
                raise ValueError("conjunction requires valid first-passage leaves")
            if not isclose(leaf.prediction.horizon_ns, self.prediction.horizon_ns, rel_tol=0., abs_tol=1e-9):
                raise ValueError("conjunction children must share a physical horizon")
            for duration in (leaf.prediction.horizon_ns, leaf.prediction.dwell_ns):
                frames = duration / self.protocol.stride_ns
                if not isfinite(frames) or not isclose(frames, round(frames), rel_tol=0., abs_tol=1e-9):
                    raise ValueError("conjunction durations must align to the common observation grid")

    @property
    def leaves(self):
        return tuple(leaf for child in self.prediction.children for leaf in child.leaves)

    @property
    def hash(self):
        return _task_hash(self.raw)

    @property
    def horizon_frames(self):
        return self.prediction.children[0].horizon_frames

    @property
    def lead_count(self):
        """Onset leads identifiable for every leaf, even when dwell lengths differ."""
        return self.horizon_frames - max(leaf.dwell_frames for leaf in self.leaves) + 1


def parse_task(data: str | dict, *, task_id: str | None = None) -> TaskSpec | CompoundTaskSpec:
    """Parse a scalar prediction or an AND tree in the existing task DSL."""
    if isinstance(data, str):
        raw = yaml.safe_load(data)
    elif isinstance(data, dict):
        raw = json.loads(json.dumps(data))
    else:
        raise TypeError("task DSL must be YAML text or a dict")
    if isinstance(raw, dict) and "task" in raw:
        raw = raw["task"]
    return _parse_task_document(raw, task_id=task_id)


def _parse_task_document(raw, *, task_id=None, inherited=None, depth=0):
    if not isinstance(raw, dict):
        raise ValueError("task DSL must be a mapping")
    if depth > 16:
        raise ValueError("conjunction exceeds maximum nesting depth")
    is_compound = isinstance(raw.get("prediction"), dict) and raw["prediction"].get("type") == "and"
    required = {"prediction"} if is_compound else {"observable", "prediction"}
    missing = required - raw.keys()
    if missing:
        raise ValueError(f"task is missing {sorted(missing)}")
    settings = {}
    for key in ("protocol", "condition", "budget"):
        value = raw.get(key, {})
        if not isinstance(value, dict):
            raise ValueError(f"{key} must be a mapping")
        settings[key] = {**(inherited or {}).get(key, {}), **value}
    budget = Budget(**_pick(settings["budget"],
                            "max_dim", "max_history_ns", "max_program_nodes"))
    protocol = Protocol(**_pick(settings["protocol"],
                                "observed_history_ns", "stride_ns"))
    condition = _parse_condition(settings["condition"])
    common = dict(
        id=task_id or raw.get("id") or "task",
        name=raw.get("name", ""),
        condition=condition,
        budget=budget,
        protocol=protocol,
        raw={**raw, **settings} if inherited is not None else raw,
    )
    if is_compound:
        children = raw["prediction"].get("children")
        if "observable" in raw or set(raw["prediction"]) != {"type", "children"} or not isinstance(children, list):
            raise ValueError("conjunction expects a prediction with a children list and no root observable")
        try:
            compiled = tuple(_parse_task_document(child, inherited=settings, depth=depth + 1) for child in children)
        except ValueError as exc:
            raise ValueError(f"invalid conjunction child: {exc}") from exc
        return CompoundTaskSpec(prediction=ConjunctivePrediction(compiled), **common)
    return TaskSpec(observable=parse_node(raw["observable"]), prediction=_parse_prediction(raw["prediction"]), **common)


def _parse_prediction(raw: dict) -> Prediction:
    if not isinstance(raw, dict):
        raise ValueError("prediction must be a mapping")
    cores = raw.get("circular_cores")
    if cores is not None:
        if not isinstance(cores, dict) or set(cores) != {"centers_rad", "half_width_rad", "initial_dwell_frames"}:
            raise ValueError("circular_cores requires centers_rad, half_width_rad and initial_dwell_frames")
        if not isinstance(cores["centers_rad"], (list, tuple)):
            raise ValueError("centers_rad must be a sequence of angles")
        cores = CircularCores(tuple(cores["centers_rad"]), float(cores["half_width_rad"]), cores["initial_dwell_frames"])
    return Prediction(
        type=raw.get("type", "path"),
        horizon_ns=float(raw.get("horizon_ns", 5.0)),
        threshold=None if raw.get("threshold") is None else float(raw["threshold"]),
        direction=raw.get("direction"),
        dwell_ns=float(raw.get("dwell_ns", 0.0)),
        unit=raw.get("unit", "dimensionless"),
        circular_cores=cores,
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


def _task_hash(raw):
    payload = json.dumps(_canonical_raw(raw), sort_keys=True, separators=(",", ":"))
    return sha256(payload.encode()).hexdigest()
