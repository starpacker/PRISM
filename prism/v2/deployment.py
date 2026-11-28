"""Deploy a frozen projector and shared stochastic dynamics on a physical prefix."""

from dataclasses import asdict, dataclass
from numbers import Integral
from time import perf_counter

import mdtraj as md
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from prism.v2.labels import circular_initial_core, in_state
from prism.v2.operators import MappingSpec, Node, Structure, execute
from prism.v2.query_projector import _operand_supports
from prism.v2.taskspec import CompoundTaskSpec, TaskSpec


ATOM_FIELDS = ("mass", "residue_index", "residue_name", "atom_name", "chain_id", "element")


def structure_from_pdb(path):
    """Read one static conformer. Named residues always denote PDB resSeq."""
    trajectory = md.load_pdb(str(path))
    if trajectory.n_frames != 1:
        raise ValueError("reference PDB must contain one static conformer")
    residues = [(r.chain.chain_id or "", r.resSeq) for r in trajectory.topology.residues]
    if len(set(residues)) != len(residues):
        raise ValueError("PDB contains ambiguous chain/resSeq addresses (e.g. insertion codes)")
    atoms = list(trajectory.topology.atoms)
    if not atoms or any(a.element is None or a.element.mass <= 0 for a in atoms):
        raise ValueError("reference PDB needs named atoms with elemental masses")
    return Structure(trajectory.xyz.astype(float), np.array([a.element.mass for a in atoms]),
                     np.array([a.residue.resSeq for a in atoms]), np.array([a.residue.name for a in atoms]),
                     np.array([a.name for a in atoms]), np.array([a.residue.chain.chain_id or "" for a in atoms]),
                     np.array([a.element.symbol for a in atoms]))


def _node_document(node):
    raw = {"op": node.op}
    if node.op in {"center", "mass_center"}:
        raw["select"] = asdict(node.args[0])
        return raw
    children = [a for a in node.args if isinstance(a, Node)]
    for key, child in zip("abcd", children):
        raw[key] = _node_document(child)
    parameters = {"gyration": ("mass_weighted",), "distance": ("quantize",),
                  "contact_fraction": ("cutoff_nm", "softness_nm"),
                  "soft_contact": ("cutoff_nm", "softness_nm"), "safe_ratio": ("eps",)}
    raw.update(zip(parameters.get(node.op, ()), node.args[len(children):], strict=True))
    return raw


def _atom_identity(reference, index):
    return dict(index=int(index), chain=str(reference.chain_id[index]),
                resseq=int(reference.residue_index[index]), residue=str(reference.residue_name[index]),
                atom=str(reference.atom_name[index]), element=str(reference.element[index]))


@dataclass(frozen=True)
class PreparedForecast:
    task: TaskSpec
    reference_structure: Structure
    mapping: MappingSpec
    histories: tuple
    references: tuple
    trace: tuple
    selection_task_hash: str
    observed_frames: int
    last_time_ns: float
    state_budget: int
    state_scalars: int
    initial_core: int | None
    preparation_seconds: float

    @property
    def kinds(self):
        return tuple(v.node.op for v in self.mapping.variables)

    @property
    def retained_frames(self):
        return tuple(len(x) for x in self.histories)

    @property
    def persistent_scalars(self):
        """The relational kernel stores one physical chart value per retained frame."""
        return sum(self.retained_frames)

    def metadata(self):
        variables = []
        for i, variable in enumerate(self.mapping.variables):
            groups = tuple(_operand_supports(variable.node, self.reference_structure))
            support = sorted({a for group in groups for a in group})
            variables.append(dict(id=variable.id, operator=variable.node.op, unit=variable.node.unit,
                                  atoms=[_atom_identity(self.reference_structure, a) for a in support],
                                  operand_indices=groups, retained_frames=self.retained_frames[i],
                                  reference_value=self.references[i]))
        document = dict(grammar=self.mapping.grammar, schema=self.mapping.schema,
                        variables=[dict(id=v.id, node=_node_document(v.node)) for v in self.mapping.variables])
        return dict(task_sha256=self.task.hash, selection_task_sha256=self.selection_task_hash,
                    mapping_sha256=self.mapping.hash, mapping=document, variables=variables,
                    state_budget=self.state_budget, encoded_history_scalars=self.state_scalars,
                    persistent_scalars=self.persistent_scalars, persistent_bytes_per_path=8*self.persistent_scalars,
                    observed_frames=self.observed_frames, decision_time_ns=self.last_time_ns,
                    stride_ns=self.task.protocol.stride_ns, horizon_steps=self.task.horizon_frames,
                    observation_ns=(self.observed_frames-1)*self.task.protocol.stride_ns,
                    supplied_coordinate_scalars=3*self.reference_structure.n_atoms*self.observed_frames,
                    readout_initial_core=self.initial_core, trace=self.trace,
                    preparation_seconds=self.preparation_seconds)


def _validate_inputs(task, reference, observed, times_ns):
    if reference.n_frames != 1 or observed.n_frames != task.protocol.history_frames:
        raise ValueError("supply one static structure and exactly the declared observed prefix")
    for name in ATOM_FIELDS:
        a, b = getattr(reference, name), getattr(observed, name)
        if a is not b and not np.array_equal(a, b):
            raise ValueError(f"prefix topology disagrees with static {name}")
    times = np.asarray(times_ns, dtype=float)
    dt = task.protocol.stride_ns
    if (times.shape != (observed.n_frames,) or not np.isfinite(times).all()
            or not np.allclose(np.diff(times), dt, rtol=0, atol=1e-6)):
        raise ValueError("prefix clock must contain the declared consecutive timestamps in ns")
    for duration in (task.protocol.observed_history_ns, task.prediction.horizon_ns, task.prediction.dwell_ns):
        if not np.isfinite(duration) or not np.isclose(duration/dt, round(duration/dt), rtol=0, atol=1e-8):
            raise ValueError("task durations must align with the physical clock")
    if task.prediction.type in {"first_passage", "circular_first_passage"} and task.dwell_frames > task.horizon_frames:
        raise ValueError("event dwell exceeds the forecast horizon")
    return float(times[-1])


def prepare_forecast(task, reference, observed, times_ns, *, policy, state_budget, selection_task=None,
                     max_adds=2, history_policy=None):
    """Select physical variables from the supplied prefix. The true target always stays first.

    For a task-swap control only auxiliary definitions transfer. The true task's
    topology binding, retained history allocation and readout are recomputed.
    """
    start = perf_counter()
    decision_time = _validate_inputs(task, reference, observed, times_ns)
    if (isinstance(state_budget, bool) or not isinstance(state_budget, Integral) or state_budget <= 0
            or isinstance(max_adds, bool) or not isinstance(max_adds, Integral) or not 0 <= max_adds <= 2):
        raise ValueError("expected a positive integer state budget and 0 to 2 additions")
    from prism.v2.progressive_projector import materialize

    description = task if selection_task is None else selection_task
    if description.protocol != task.protocol:
        raise ValueError("task swap must use the same observed prefix and physical clock")
    if max_adds == 0:
        projection = materialize(task, reference, observed, (), state_budget=state_budget)
        trace = (dict(action="STOP", reason="fixed_target_only"),)
    else:
        if policy is None:
            raise ValueError("a frozen projector is required for learned selection")
        selected = policy.project(description, reference, observed, state_budget=state_budget, max_adds=max_adds)
        trace = tuple(selected.trace)
        if selection_task is None:
            projection = selected
        else:
            from prism.v2.progressive_projector import InfeasibleMapping
            try:
                projection = materialize(task, reference, observed, selected.auxiliaries, state_budget=state_budget)
            except InfeasibleMapping as exc:
                projection = materialize(task, reference, observed, (), state_budget=state_budget)
                trace += (dict(action="STOP", reason="infeasible_transferred_mapping", detail=str(exc)),)
    if history_policy is not None:
        previous = projection
        projection = history_policy.project(task, reference, observed, previous.auxiliaries, state_budget=state_budget)
        if projection.mapping.hash != previous.mapping.hash:
            raise ValueError("the history policy changed the fixed executable mapping")
        trace += tuple(projection.trace)
        trace += (dict(action="SET_HISTORY", previous_frames=previous.retained_frames,
                       retained_frames=projection.retained_frames),)
    mapping = projection.mapping
    histories = tuple(np.array(x, dtype=float, copy=True) for x in
                      (projection.target_history, *projection.auxiliary_histories))
    if len(histories) != mapping.dim or mapping.variables[0].node != task.observable:
        raise ValueError("deployed mapping must preserve the original target and its physical channels")
    for x in histories:
        if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
            raise ValueError("physical histories must be finite, nonempty vectors")
        x.flags.writeable = False
    counts = tuple(len(x) for x in histories)
    storage = sum(h*(2 if v.node.op == "torsion" else 1) for h,v in zip(counts, mapping.variables))
    if (storage != projection.state_scalars or storage > state_budget or max(counts) > observed.n_frames
            or not task.budget.allows(mapping, (max(counts)-1)*task.protocol.stride_ns)):
        raise ValueError("deployed mapping exceeds the declared history, variable, program or state budget")
    refs = tuple(float(x) for x in mapping.project(reference)[0])
    if not np.isfinite(refs).all():
        raise ValueError("nonfinite static reference value")
    core = None
    if task.prediction.type == "circular_first_passage":
        core = circular_initial_core(task, execute(task.observable, observed))
        if core is None:
            raise ValueError("ineligible observed prefix for circular first passage")
    return PreparedForecast(task, reference, mapping, histories, refs, trace, description.hash,
                            observed.n_frames, decision_time, int(state_budget), storage,
                            core, perf_counter()-start)


def generate_forecasts(model, prepared_list, *, innovations=None, seed=None, draws=None):
    """Generate [window, draw, positive-time step, variable] without a truth input."""
    from prism.v2.relational_dynamics import generate_paths

    if not len(prepared_list):
        raise ValueError("need at least one prepared window")
    first = prepared_list[0]
    grid = first.task.protocol.stride_ns
    horizon = first.task.horizon_frames
    if not np.isclose(grid, model.stride_ns, atol=1e-12, rtol=0):
        raise ValueError("task clock differs from the trained model clock")
    for row in prepared_list:
        if (row.kinds != first.kinds or row.retained_frames != first.retained_frames
                or row.task.horizon_frames != horizon or row.task.protocol.stride_ns != grid):
            raise ValueError("batch must have common physical kinds, retained lengths and generation clock")
    histories = [np.stack([r.histories[i] for r in prepared_list]) for i in range(len(first.histories))]
    references = np.asarray([r.references for r in prepared_list]).T
    if innovations is None:
        if (seed is None or isinstance(draws, bool) or not isinstance(draws, Integral) or draws < 1):
            raise ValueError("seed and positive draw count are required without explicit innovations")
        return generate_paths(model, first.kinds, histories, references, seed=seed, draws=draws, steps=horizon)
    if (seed is not None or draws is not None or innovations.ndim != 4
            or innovations.shape[0] != len(prepared_list) or innovations.shape[2:] != (horizon, len(histories))):
        raise ValueError("explicit innovations must match the requested batch, horizon and physical variables")
    return generate_paths(model, first.kinds, histories, references, innovations=innovations)


def readout_paths(task, target_paths, *, initial_core=None, initial_value=None):
    """Read task outputs from generated targets in physical units, preserving dwell and censoring."""
    paths = np.asarray(target_paths, dtype=float)
    if isinstance(task, CompoundTaskSpec):
        return _readout_conjunction(task, paths, initial_core)
    if paths.ndim != 2 or not len(paths) or paths.shape[1] != task.horizon_frames or not np.isfinite(paths).all():
        raise ValueError("readout requires finite physical paths covering the task horizon")
    pred = task.prediction
    if pred.type == "path":
        return {}
    if pred.type not in {"first_passage", "circular_first_passage"}:
        states = in_state(paths, pred.threshold, pred.direction)
        if pred.type == "occupancy":
            return dict(occupancy_samples=states.mean(axis=1))
        if pred.type == "transition":
            if initial_value is None or not np.isfinite(initial_value):
                raise ValueError("transition readout requires the observed initial target")
            return dict(initial_state=bool(in_state(initial_value, pred.threshold, pred.direction)),
                        final_state_probability=float(states[:, -1].mean()))
        if pred.type == "threshold":
            return dict(event_probability=float(states.any(axis=1).mean()))
    cdf = _passage_reached(task, paths, initial_core).mean(axis=0)
    return dict(onset_cdf=cdf, event_probability=float(cdf[-1]))


def _passage_reached(task, paths, initial_core):
    pred = task.prediction
    if pred.type == "circular_first_passage":
        cores = pred.circular_cores
        if (isinstance(initial_core, bool) or not isinstance(initial_core, Integral)
                or not 0 <= initial_core < len(cores.centers_rad)):
            raise ValueError("circular readout requires the known initial core")
        chunks = sliding_window_view(cores.classify(paths), task.dwell_frames, axis=1)
        entered = (chunks[..., 0] >= 0) & (chunks[..., 0] != initial_core)
        onsets = entered & (chunks == chunks[..., :1]).all(axis=-1)
    else:
        states = in_state(paths, pred.threshold, pred.direction)
        onsets = sliding_window_view(states, task.dwell_frames, axis=1).all(axis=-1)
    return np.logical_or.accumulate(onsets, axis=1)


def _readout_conjunction(task, paths, initial_cores):
    leaves = task.leaves
    if (paths.ndim != 3 or paths.shape[0] != len(leaves) or not paths.shape[1]
            or paths.shape[2] != task.horizon_frames or not np.isfinite(paths).all()):
        raise ValueError("conjunction requires finite paired paths with axes [leaf, draw, time]")
    if initial_cores is None:
        initial_cores = (None,) * len(leaves)
    if np.shape(initial_cores) != (len(leaves),):
        raise ValueError("conjunction requires one initial-core entry per leaf")
    reached = tuple(_passage_reached(leaf, path, core)
                    for leaf, path, core in zip(leaves, paths, initial_cores, strict=True))
    paired = np.stack([item[:, :task.lead_count] for item in reached])
    # With unequal dwells, a terminal joint event may occur after the common onset grid.
    terminal = np.logical_and.reduce([item[:, -1] for item in reached])
    return dict(onset_cdf=paired.all(axis=0).mean(axis=0), child_onset_cdf=paired.mean(axis=1),
                event_probability=float(terminal.mean()))
