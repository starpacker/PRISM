"""Register Q1/Q2/Q3 from reference PDB files without opening the MD replicas."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tomllib

import mdtraj
import numpy as np

from prism.geometry import residue_centers
from prism.tasks import reference_tasks
from scripts.audit_data import dump


def main():
    source = Path("data/splits/atlas_phase2_cohort.json")
    local = tomllib.loads(Path("configs/local.toml").read_text())
    root = Path(local["paths"]["atlas"])
    config = local["smoke"]
    cohort = json.loads(source.read_bytes())["cohort"]
    tasks = {}
    for row in cohort:
        system = row["system"]
        path = root / system / f"{system}.pdb"
        trajectory = mdtraj.load_pdb(str(path))
        atoms = list(trajectory.topology.atoms)
        masses = np.array([atom.element.mass for atom in atoms])
        residue_ids = np.array([atom.residue.index for atom in atoms])
        positions = residue_centers(trajectory.xyz[0], masses, residue_ids)
        if len(positions) != row["n_residues"]:
            raise ValueError(f"{system} topology length differs from cohort registration")
        registry = reference_tasks(positions, 1., config["contact_threshold_nm"], config["min_sequence_separation"])
        tasks[system] = dict(reference_sha256=sha256(path.read_bytes()).hexdigest(),
                             tasks=[asdict(task) for task in registry])
    dump(Path("data/splits/atlas_phase2_tasks.json"), dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        cohort_sha256=sha256(source.read_bytes()).hexdigest(),
        schedule_ns=[1., 5.], trajectory_access=False, systems=tasks,
    ))
    print(f"Registered physical tasks for {len(tasks)} static references.")


if __name__ == "__main__":
    main()
