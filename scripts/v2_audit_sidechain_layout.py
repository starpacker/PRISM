"""Replay physical region and layout proposals on native permitted ATLAS prefixes."""

from hashlib import sha256
import json

import mdtraj as md
import numpy as np

from prism.v2.operators import execute
from prism.v2.query_projector import _operand_supports
from prism.v2.sidechain_proposer import SidechainRegionProposer, expanded_bank
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_evaluate_deployed_prism as deploy
from scripts import v2_train_layout_proposer as layout
from scripts import v2_train_region_proposer as base
from scripts import v2_train_sidechain_proposer as side


def main():
    prior, cfg = side.configuration()
    _, _, registration = layout.registered()
    concrete = layout.load_checkpoints()
    side_fit = base.read(side.DEST/"fit.json")
    chooser = SidechainRegionProposer.from_state(side_fit["models"]["expanded_matched"])
    cases = sorted((c for c in prior["development"] if c["track"] == "validation_protein"),
                   key=lambda c: c["system"])[:3]
    jobs, audits = [], []
    for case in cases:
        reference, topology, source = deploy.static_data(case)
        with md.open(str(source)) as stream:
            prefix, clock = deploy.raw_window(stream, reference, 0, prior["decision_origin"]+1)
        bank = expanded_bank(reference, limit=prior["anchor_limit"])
        physical = [c for c in bank if c.name == "sidechain_chi1"]
        xyz = md.Trajectory(prefix.xyz_nm.astype(np.float32), topology)
        quartets, result = md.compute_chi1(xyz, periodic=False)
        native = {tuple(row): i for i, row in enumerate(quartets)}
        errors = []
        for row in physical:
            quartet = tuple(i for group in _operand_supports(row.node, reference) for i in group)
            if quartet not in native:
                raise ValueError("physical chi1 candidate is missing in native all-atom reference")
            angles = execute(row.node, prefix)
            delta = np.angle(np.exp(1j * (angles - result[:, native[quartet]])))
            errors.append(float(np.max(np.abs(delta))))
        if errors and max(errors) > 1e-5:
            raise ValueError("physical chi1 exceeded independent angular parity tolerance")
        audits.append(dict(system=case["system"], novel_sidechain_programs=len(physical),
                           values=len(physical)*len(clock), max_circular_error=max(errors, default=0.)))
        n_ca = int(np.count_nonzero(reference.atom_name == "CA"))
        for family, legacy in base.task_list(deploy.source_root(), case, n_ca, base.protocols()):
            named, positional, _ = deploy.translate(legacy.raw, reference, topology)
            first = chooser.propose(named, reference, prefix)
            other = chooser.propose(positional, reference, prefix)
            mapping, info = concrete.propose(named, reference, prefix)
            duplicate, alias_info = concrete.propose(positional, reference, prefix)
            if first.hash != other.hash or mapping is None or duplicate is None or mapping.hash != duplicate.hash:
                raise ValueError("equivalent TaskSpecs proposed different physical programs")
            if info["action"] != alias_info["action"] or sum(info["history"]) != 3:
                raise ValueError("inconsistent action or retained-state budget")
            payload = mapping.project(prefix)
            if not np.isfinite(payload).all() or payload.shape[1] != mapping.dim:
                raise ValueError("retained program did not execute")
            jobs.append(dict(system=case["system"], family=family, legacy_task_sha256=legacy.hash,
                mapping_sha256=mapping.hash, one_mapping_sha256=first.hash,
                proposal=info, first=first.provenance, clock_ns=clock.tolist(),
                physical_prefix_sha256=sha256(payload.tobytes()).hexdigest()))
    coverage._write(layout.DEST / "native_audit.json", dict(
        first_config_sha256=cfg["sha256"], second_config_sha256=registration["sha256"],
        first_weights_sha256=base.file_hash(side.DEST/"fit.json"),
        second_weights_sha256=base.file_hash(layout.DEST/"fit.json"),
        n_tasks=len(jobs), policies_use_only_prefix=True, chi1_audit=audits, rows=jobs))


if __name__ == "__main__":
    main()
