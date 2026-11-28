"""Replay equivalent task descriptions through the deployed Projector on native prefixes."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import tomllib

import mdtraj as md
import numpy as np

from prism import data
from prism.v2 import atlas
from prism.v2.query_projector import project_query
from prism.v2.taskspec import parse_task
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_multitask as joint
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_replay_atlas_context import positional_task_description, restore_ranker


def equivalent(task, family, reference):
    if family != "T11":
        return positional_task_description(task, reference), "topology_positions"
    explicit = dict(task.raw, id=f"{task.id}_mass_weighted", observable={"op": "gyration", "mass_weighted": True})
    return parse_task(json.dumps({"task": explicit}, sort_keys=True)), "explicit_mass_weighting"


def atom_support(mapping):
    return tuple(mapping.provenance.get("target_atoms", mapping.provenance.get("atom_indices", ()))), tuple(
        mapping.provenance.get("context_atoms", ()))


def audit_prefix(root, case, registered, protocol, prefix, ranker):
    started = time.perf_counter()
    origin = prefix["origin"]
    row = next(w for w in registered["risk"] if w["origin"] == origin)
    pdb = root / case["pdb"]
    replica = data.inspect_atlas(pdb, case["replica"])
    if (coverage._digest(pdb) != case["pdb_sha256"] or coverage._tag(replica.path) != case["xtc_stat"]
            or sha256(replica.sequence.encode()).hexdigest() != case["seq_hash"]):
        raise ValueError("the native description-audit prefix differs from its registration")
    stride = round(protocol["stride_ns"]/replica.dt_ns)
    history = protocol["retained_history_frames"][0]
    observed = atlas.build_structure(replica, np.arange(origin-history+1, origin+1)*stride)
    reference = replace(observed, xyz_nm=md.load_pdb(str(pdb)).xyz.astype(float))
    local = {q["task"]["id"]: q for q in case["queries"]}
    outcomes = []
    for family, task_id in row["tasks"].items():
        if family == "T11":
            target = joint.global_query(protocol, reference, observed, registered)
            task, expected = target.task, target.bound.atom_indices
        else:
            task = parse_task(local[task_id]["task"])
            expected = tuple(sorted(local[task_id]["atom_indices"]))
        alias, form = equivalent(task, family, reference)
        original, original_values = ranker.project(task, reference, observed, allow_stop=False, bank="typed", semantic=True)
        changed, changed_values = ranker.project(alias, reference, observed, allow_stop=False, bank="typed", semantic=True)
        original_support, changed_support = atom_support(original), atom_support(changed)
        exact = project_query(alias, observed)
        if (alias.hash == task.hash or original_support[0] != expected or changed_support != original_support
                or exact.atom_indices != expected or original.dim != changed.dim or original.dim != 2
                or original.variables[1].node != changed.variables[1].node):
            raise ValueError("the equivalent task description selected a different physical support")
        delta = float(np.max(np.abs(original_values-changed_values)))
        if delta > 1e-12 or not np.allclose(changed_values, changed.project(observed), rtol=0, atol=1e-12):
            raise ValueError("the equivalent task description changed projected observations")
        budget = dict(alias.raw.get("budget", {}), max_dim=1)
        limited = parse_task(dict(alias.raw, budget=budget))
        mapping, retained = ranker.project(limited, reference, observed, allow_stop=False, bank="typed", semantic=True)
        if mapping.dim != 1 or atom_support(mapping) != (expected, ()) or not np.array_equal(retained, exact.values):
            raise ValueError("the one-variable budget failed to preserve the exact target")
        outcomes.append(dict(family=family, query=task_id, equivalent_form=form, original_sha256=task.hash,
                             equivalent_sha256=alias.hash, original_target_atoms=original_support[0],
                             equivalent_target_atoms=changed_support[0], original_auxiliary_atoms=original_support[1],
                             equivalent_auxiliary_atoms=changed_support[1], operator=original.provenance["context_operator"],
                             max_projected_delta=delta, one_variable_budget_atoms=expected))
    if coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("source changed while opening the allowed prefix")
    return dict(record=prefix["record"], origin=origin, tasks=outcomes, prefix_only_s=time.perf_counter()-started)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("selector", "r3-registry", "protocol", "contact-reference", "source", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    cases, protocol, _, _, parents, _ = joint.load_inputs(args)
    p = {name: args.source.with_suffix(f".{name}.json") for name in ("config", "fit", "summary", "replay")}
    documents = {name: json.loads(path.read_bytes()) for name, path in p.items()}
    if (documents["config"]["parents"] != parents or documents["replay"]["failures"] or documents["summary"]["failures"]
            or any(documents["summary"][name+"_sha256"] != coverage._digest(p[name]) for name in ("config", "fit", "replay"))):
        raise ValueError("the restored ranker or its independent-prefix registration changed")
    ranker = restore_ranker(documents["fit"]["rankers"]["learned"])
    registry = {controls._case_key(case): (case, entry) for case, _, entry in cases}
    root = Path(tomllib.loads((coverage.ROOT / "configs/local.toml").read_text())["paths"]["atlas"])
    started = time.perf_counter()
    results = [audit_prefix(root, *registry[controls._case_key(prefix["record"])], protocol, prefix, ranker)
               for prefix in documents["replay"]["results"]]
    counts = Counter((r["record"]["track"], task["family"]) for r in results for task in r["tasks"])
    if len(counts) != 9 or set(counts.values()) != {2}:
        raise ValueError("the description audit missed a task or development role")
    files = ("scripts/v2_audit_atlas_multitask_descriptions.py", "scripts/v2_benchmark_atlas_multitask.py",
             "scripts/v2_replay_atlas_context.py", "prism/v2/context_projector.py", "prism/v2/query_projector.py")
    coverage._write(args.out, dict(schema="prism-atlas-task-description-audit-v1", failures=[], results=results,
        checked_descriptions=sum(counts.values()), elapsed_s=time.perf_counter()-started,
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        code_sha256={name: coverage._digest(coverage.ROOT / name) for name in files},
        source_sha256={str(path): coverage._digest(path) for path in p.values()}))
    print(args.out, coverage._digest(args.out), f"{sum(counts.values())} checked task descriptions", flush=True)


if __name__ == "__main__":
    main()
