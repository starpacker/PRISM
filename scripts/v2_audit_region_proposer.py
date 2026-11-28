"""Replay the trained region proposer from new PDBs and legal native prefixes."""

from hashlib import sha256

import mdtraj as md
import numpy as np

from prism.v2.deployment import structure_from_pdb
from prism.v2.operators import execute
from prism.v2.region_proposer import RegionProposer
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_evaluate_deployed_prism as deploy
from scripts import v2_train_region_proposer as train


def main():
    cfg = train.frozen()
    fit = train.read(train.DEST / "fit.json")
    if fit["config_sha256"] != cfg["sha256"]:
        raise ValueError("checkpoint is not from the frozen region-proposer configuration")
    proposer = RegionProposer.from_state(fit["models"]["120"]["learned"])
    root = deploy.source_root()
    cases = sorted((c for c in cfg["development"] if c["track"] == "validation_protein"),
                   key=lambda c: c["system"])[:3]
    jobs = []
    for case in cases:
        reference, topology, source = deploy.static_data(case)
        if reference.n_atoms != topology.n_atoms:
            raise ValueError("topology changed during public input binding")
        with md.open(str(source)) as stream:
            prefix, clock = deploy.raw_window(stream, reference, 0, cfg["decision_origin"] + 1)
        tasks = train.task_list(root, case, int(np.count_nonzero(reference.atom_name == "CA")),
                                train.protocols())
        for family, legacy in tasks:
            named, positional, _ = deploy.translate(legacy.raw, reference, topology)
            selected = proposer.propose(named, reference, prefix)
            alias = proposer.propose(positional, reference, prefix)
            if selected.hash != alias.hash:
                raise ValueError("equivalent task addressing changed a physical region")
            states = selected.project(prefix)
            independently = execute(selected.variables[0].node, prefix)
            if states.shape != (cfg["decision_origin"] + 1, 1) or not np.array_equal(states[:, 0], independently):
                raise ValueError("physical program did not compile to the same observed coordinate")
            jobs.append(dict(system=case["system"], cluster=case["cluster"], family=family,
                legacy_task_sha256=legacy.hash, named_task_sha256=named.hash,
                positional_task_sha256=positional.hash, mapping_sha256=selected.hash,
                clock_ns=clock.tolist(), candidate_program=selected.provenance,
                variable_prefix_sha256=sha256(states.tobytes()).hexdigest()))
    coverage._write(train.DEST / "named_prefix_audit.json", dict(fit_sha256=train.file_hash(train.DEST / "fit.json"),
        config_sha256=cfg["sha256"], trajectories=len(cases), tasks=len(jobs),
        reference_future_coordinates_read=0, measurements=jobs))


if __name__ == "__main__":
    main()
