"""P0 task registry: the 18 v2 tasks as declarative requirements.

The registry does **not** instantiate concrete residue/atom selections — those
depend on the system and are chosen by the mapping layer.  It records what each
task needs, so coverage against the real local data is auditable instead of
assumed.

Status values
-------------
``ready``     data present and evaluator implemented
``partial``   data present but a horizon/coverage limit applies
``blocked``   a required dataset or evaluator is absent
``planned``   implementable with existing pieces, not yet wired
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TaskRequirement:
    id: str
    name: str
    observable: str                 # DSL program template
    prediction: str                 # path / threshold / first_passage / occupancy / transition
    horizon_ns: tuple[float, float]
    datasets: tuple[str, ...]
    needs: tuple[str, ...] = ()     # "hydrogens", "sidechain", "dssp", "reference"
    evaluator: str = ""
    status: str = "planned"
    notes: str = ""


#: Task table from design v2.0 §6 (T01–T18).
TASKS: tuple[TaskRequirement, ...] = (
    TaskRequirement("T01", "residue-pair distance", "distance(center(A:i:CA),center(A:j:CA))",
                    "path", (0.5, 50.0), ("ATLAS", "mdCATH"),
                    evaluator="pair_distance", status="ready",
                    notes="continuous future path and distance distribution"),
    TaskRequirement("T02", "local backbone torsion", "torsion(N,CA,C,N_next)",
                    "path", (0.1, 5.0), ("ATLAS",),
                    evaluator="torsion_path", status="ready",
                    notes="circular phi/psi path; basin transition is a derived label"),
    TaskRequirement("T03", "sidechain rotamer transition", "torsion(CA,CB,CG,CD)",
                    "first_passage", (0.5, 10.0), ("ATLAS",),
                    needs=("sidechain",), evaluator="rotamer_basin", status="ready",
                    notes="needs dihedral atom quadruplets; missing atoms drop the site"),
    TaskRequirement("T04", "local contact formation/breaking",
                    "contact_fraction(center(A:i),center(A:j),cutoff_nm=0.8)",
                    "transition", (1.0, 50.0), ("ATLAS", "mdCATH"),
                    evaluator="contact_state", status="ready",
                    notes="threshold + dwell define a stable state"),
    TaskRequirement("T05", "hydrogen-bond formation/breaking",
                    "distance(N_donor, O_acceptor) with angle filter",
                    "transition", (1.0, 20.0), ("ATLAS", "mdCATH"),
                    needs=("hydrogens",), evaluator="hbond_state", status="partial",
                    notes="both datasets carry H; mdCATH sampling interval is 1 ns"),
    TaskRequirement("T06", "loop motion", "displacement of loop CA after core alignment",
                    "path", (1.0, 50.0), ("ATLAS", "mdCATH"),
                    evaluator="aligned_displacement", status="planned",
                    notes="requires a stable core definition per system"),
    TaskRequirement("T07", "local secondary-structure change", "dssp class of fixed segment",
                    "transition", (1.0, 100.0), ("ATLAS", "mdCATH"),
                    needs=("dssp",), evaluator="dssp_state", status="ready",
                    notes="mdCATH ships dssp; ATLAS computed with mdtraj"),
    TaskRequirement("T08", "local flexibility", "future RMSF relative to core",
                    "path", (5.0, 100.0), ("ATLAS", "mdCATH"),
                    evaluator="window_rmsf", status="planned",
                    notes="outcome is a distribution over the window"),
    TaskRequirement("T09", "domain hinge", "inter-domain distance and hinge angle",
                    "path", (5.0, 100.0), ("ATLAS", "mdCATH"),
                    evaluator="domain_pose", status="planned",
                    notes="needs per-system domain annotation"),
    TaskRequirement("T10", "long-range contact network rearrangement",
                    "contact count between sequence-distant regions",
                    "transition", (5.0, 100.0), ("ATLAS", "mdCATH"),
                    evaluator="network_state", status="planned",
                    notes="non-local correlation is not causal allostery"),
    TaskRequirement("T11", "global compactness", "gyration(mass_weighted=True)",
                    "first_passage", (5.0, 100.0), ("ATLAS", "mdCATH"),
                    evaluator="rg_threshold", status="ready",
                    notes="threshold crossing of Rg"),
    TaskRequirement("T12", "SASA / interface exposure", "SASA of a selected region",
                    "path", (1.0, 50.0), ("ATLAS", "mdCATH"),
                    needs=("hydrogens",), evaluator="sasa", status="planned",
                    notes="geometric definition; mdtraj shrake_rupley"),
    TaskRequirement("T13", "pocket entrance opening", "geometric mouth distance/area",
                    "occupancy", (1.0, 20.0), ("ATLAS",),
                    evaluator="pocket_proxy", status="planned",
                    notes="proxy only; not evidence of druggability"),
    TaskRequirement("T14", "cryptic pocket appearance",
                    "independent cavity volume + accessibility", "first_passage",
                    (5.0, 100.0), ("ATLAS", "mdCATH"),
                    evaluator="cavity_evaluator", status="blocked",
                    notes="requires a cavity evaluator not present locally; "
                          "must be validated separately before use"),
    TaskRequirement("T15", "native-contact formation", "Q = native contact fraction",
                    "path", (10.0, 100.0), ("mdCATH",),
                    needs=("reference",), evaluator="native_q", status="ready",
                    notes="reference structure is legal static information"),
    TaskRequirement("T16", "thermal unfolding", "Q/Rg/SS unfolding event",
                    "first_passage", (20.0, 200.0), ("mdCATH",),
                    needs=("reference",), evaluator="unfolding_survival", status="partial",
                    notes="mdCATH samples every 1 ns; short replicas require right censoring"),
    TaskRequirement("T17", "folding first passage", "native Q + RMSD basin",
                    "first_passage", (100.0, 10000.0), ("FastFolding",),
                    needs=("reference",), evaluator="folding_survival", status="blocked",
                    notes="one verified native CLN025 parent; independent long trajectories and transition coverage pending"),
    TaskRequirement("T18", "folding path and cooperative events",
                    "order of helix/contact formation", "path", (100.0, 10000.0),
                    ("FastFolding",), needs=("reference",),
                    evaluator="path_order", status="blocked",
                    notes="requires registered folding path order and long independent parent trajectories"),
)


def by_status():
    out: dict[str, list[str]] = {}
    for task in TASKS:
        out.setdefault(task.status, []).append(task.id)
    return out


def required_datasets():
    return sorted({d for t in TASKS for d in t.datasets})