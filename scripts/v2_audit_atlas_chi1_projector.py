"""Deploy a frozen static ranker on the two pre-registered chi1 sites of each development prefix."""
from argparse import ArgumentParser, Namespace
from collections import Counter
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import tomllib

from Bio.SeqUtils import seq1
import mdtraj as md
import numpy as np

from prism import data
from prism.v2 import atlas
from prism.v2.context_projector import candidate_indices, measure_context, propose_context
from prism.v2.query_projector import project_query
from prism.v2.taskspec import parse_task
from scripts import v2_audit_atlas_multitask_descriptions as legacy
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_multitask as joint
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_refit_atlas_physical_torsion import BASE, STEMS
from scripts.v2_replay_atlas_context import positional_task_description, restore_ranker

T03 = BASE / "atlas_t03_rotamer_v1/config.json"
WARM = BASE / "atlas_multitask_physical_torsion_v2"
PRIOR = BASE / "atlas_multitask_physical_torsion_descriptions_v2.json"
BANKS = ("typed", "size_matched_distance")
ROLES = {"validation_protein": 51, "validation_replica": 30, "validation_replica_3": 30}
CODE = ("scripts/v2_audit_atlas_chi1_projector.py", "prism/v2/context_projector.py", "prism/v2/operators.py",
        "prism/v2/query_projector.py", "prism/v2/atlas.py", "prism/data.py", "prism/v2/taskspec.py",
        "scripts/v2_replay_atlas_context.py", "scripts/v2_audit_atlas_multitask_descriptions.py")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return coverage._digest(Path(path))


def sources():
    registry, prior = read(T03), read(PRIOR)
    fit, summary, lineage, config = [read(WARM.with_suffix("." + name + ".json"))
                                     for name in ("fit", "summary", "lineage", "config")]
    operator = sha("prism/v2/operators.py")
    if (lineage["physical_operator_sha256"] != operator or registry["parents"]["prism/v2/operators.py"] != operator
            or summary["failures"] or prior["failures"] or len(config["training_cluster_folds"]) != 30
            or set(config["metrics"]) != {"T02", "T04", "T11"} or fit["config_sha256"] != summary["config_sha256"]
            or any(sha(n) != digest for n, digest in prior["source_sha256"].items())
            or any(sha(n) != digest for n, digest in registry["parents"].items())):
        raise ValueError("unverified frozen ranker, physical geometry, or native cohort")
    cases = [c for c in registry["cases"] if c["track"] in ROLES]
    if (registry["schema"] != "prism-atlas-T03-chi1-first-passage-v1" or (registry["width"], registry["stride_ns"],
            registry["observed_ns"], registry["future_ns"]) != (21, .1, 2., 5.)
            or Counter(c["track"] for c in cases) != ROLES or len({controls._case_key(c) for c in cases}) != len(cases)
            or any(len(c["queries"]) != 2 for c in cases)):
        raise ValueError("unverified two-site development prefix schedule")
    return cases, fit["rankers"], {str(p): sha(p) for p in (T03, PRIOR, WARM.with_suffix(".lineage.json"),
        *(Path(n) for n in prior["source_sha256"]))}


def native_prefix(root, case):
    pdb, xtc = root / case["pdb"], root / case["xtc"]
    static = md.load_pdb(str(pdb))
    sequence = "".join(seq1(r.name) for r in static.top.residues)
    if (sha(pdb) != case["pdb_sha256"] or coverage._tag(xtc) != case["xtc_stat"]
            or sha256(sequence.encode()).hexdigest() != case["seq_hash"]
            or xtc != pdb.with_name(f"{case['system']}_prod_R{case['replica']}_fit.xtc")):
        raise ValueError("frozen ATLAS prefix source changed")
    # The ordinary cohort-wide header validator checks the final frame's time.
    # For this prefix-only probe derive dt from two early samples, then let
    # atlas.build_structure validate every requested timestamp and atom count.
    with md.open(str(xtc)) as reader:
        size = len(reader)
        _, ps, _, _ = reader.read(2)
    dt = float(ps[1] - ps[0]) / 1000
    stride = round(.1 / dt)
    if stride < 1 or not np.isclose(stride * dt, .1, rtol=0, atol=1e-9):
        raise ValueError("invalid physical time grid")
    replica = data.Replica("ATLAS", case["system"], xtc, pdb, 300, case["replica"], size, dt, sequence,
                           static.n_atoms, "local_protein_fit_xtc", float(ps[0]) / 1000)
    indices = np.arange(21) * stride
    observed = atlas.build_structure(replica, indices)
    return replace(observed, xyz_nm=static.xyz.astype(float)), observed, indices.tolist(), replica.time_origin_ns


def independent_observable(node, observed):
    ordered = []
    for point in node.args:
        if hasattr(point, "op"):
            support = np.flatnonzero(point.args[0].mask(observed))
            if len(support) != 1:
                raise ValueError("the chi1 point does not have unique atomic support")
            ordered.append(int(support[0]))
    local = md.Trajectory(observed.xyz_nm[:, ordered], topology=None)
    indices = [list(range(len(ordered)))]
    if node.op == "angle":
        values = md.compute_angles(local, indices, periodic=False)[:, 0]
    elif node.op == "torsion":
        values = md.compute_dihedrals(local, indices, periodic=False)[:, 0]
    else:
        values = md.compute_distances(local, indices, periodic=False)[:, 0].astype(float)
        if node.op == "soft_contact":
            cutoff, softness = node.args[2:]
            values = 1 / (1 + np.exp((values - cutoff) / softness))
        elif node.op != "distance":
            raise ValueError("unregistered operator")
    return ordered, values


def candidate_record(c, observed, values, target):
    ordered, expected = independent_observable(c.node, observed)
    delta = float(np.max(np.abs(expected - values)))
    if (set(ordered) != set(c.atoms) or not set(c.atoms).difference(target) or delta > 1e-5):
        raise ValueError(f"auxiliary atom binding or independently read physical geometry failed for {c.name}")
    return dict(operator=c.node.op, unit=c.node.unit, indices=ordered,
                named_atoms=[[str(observed.chain_id[i]), int(observed.residue_index[i]),
                              str(observed.residue_name[i]), str(observed.atom_name[i])] for i in ordered],
                library=c.library, static_value=c.reference_value, native_error=delta, observed_values=values.tolist())


def inspect_site(q, reference, observed, ranker):
    task = parse_task(dict(id=q["id"], observable=q["observable"], prediction=dict(type="path", unit="rad", horizon_ns=5),
                           protocol=dict(observed_history_ns=2, stride_ns=.1), budget=dict(max_dim=2)))
    alias = positional_task_description(task, reference)
    bound = project_query(task, observed)
    target, expected = independent_observable(task.observable, observed)
    delta = float(np.max(np.abs(np.angle(np.exp(1j * (expected - bound.values[:, 0]))))))
    if (target != q["atom_indices"] or [str(observed.atom_name[i]) for i in target] != q["atom_names"]
            or any(observed.residue_index[i] != q["residue"] or observed.residue_name[i] != q["residue_name"] for i in target)
            or [list(g) for g in bound.operand_atom_indices] != [[i] for i in target]
            or project_query(alias, observed).operand_atom_indices != bound.operand_atom_indices
            or alias.hash == task.hash or delta > 1e-5):
        raise ValueError("incorrect ordered chi1 support, alias, or physical radian value")
    pool = propose_context(reference, bound, expanded=True)
    series = measure_context(observed, pool)
    candidates = {c.name: candidate_record(c, observed, series[:, j], target) for j, c in enumerate(pool)}
    allowed = {bank: [pool[i].name for i in candidate_indices(pool, bank)] for bank in BANKS}
    if (len(candidates) != len(pool) or not allowed["typed"] or len(allowed["typed"]) != len(allowed[BANKS[1]])
            or any(candidates[name]["operator"] != "distance" for name in allowed[BANKS[1]])):
        raise ValueError("unmatched candidate cardinalities or invalid spatial control")
    for c in pool:
        if c.library != "typed_extension":
            continue
        pair = candidates[c.name + "_distance"]["indices"]
        ordered = candidates[c.name]["indices"]
        if pair != [ordered[0], ordered[-1]]:
            raise ValueError("the distance comparator must have the same physical endpoints")
    choices = {}
    for bank in BANKS:
        start = time.perf_counter()
        deploy = dict(allow_stop=False, bank=bank, semantic=True)
        m, values = ranker.project(task, reference, observed, **deploy)
        elapsed = time.perf_counter() - start
        m2, v2 = ranker.project(alias, reference, observed, **deploy)
        allowed_stop, stop_values = ranker.project(task, reference, observed, bank=bank, semantic=True)
        name = m.provenance.get("context_name")
        if (name not in allowed[bank] or m.dim != 2 or m2.dim != 2 or m2.variables[1] != m.variables[1]
                or legacy.atom_support(m) != (tuple(sorted(target)), tuple(sorted(candidates[name]["indices"])))
                or legacy.atom_support(m2) != legacy.atom_support(m) or not np.array_equal(values, v2)
                or not np.allclose(values, m.project(observed), atol=1e-12, rtol=0)
                or not np.array_equal(values[:, 0], bound.values[:, 0])
                or not np.array_equal(values[:, 1], candidates[name]["observed_values"])
                or allowed_stop.dim not in {1, 2} or not np.array_equal(stop_values, values[:, :allowed_stop.dim])):
            raise ValueError("failed deployed route, alias or STOP check")
        choices[bank] = dict(name=name, operator=candidates[name]["operator"], aux_indices=candidates[name]["indices"],
                             optional_stop=allowed_stop.provenance.get("context_name", "stop"), project_s=elapsed,
                             max_alias_delta=float(np.max(np.abs(values-v2))))
    budget_task = parse_task(dict(alias.raw, budget=dict(max_dim=1)))
    m, values = ranker.project(budget_task, reference, observed, allow_stop=False, bank="typed", semantic=True)
    if legacy.atom_support(m) != (tuple(sorted(target)), ()) or not np.array_equal(values, bound.values):
        raise ValueError("one-variable budget lost the exact target")
    return dict(query=q["id"], residue=q["residue"], residue_name=q["residue_name"], ordered_target_indices=target,
                ordered_names=q["atom_names"], target_error_rad=delta, target_rad=bound.values[:, 0].tolist(),
                task_sha256=task.hash, positional_alias_sha256=alias.hash, one_variable_kept_exact_target=True,
                allowed=allowed, candidates=candidates, choices=choices)


def inspect_case(root, case, ranker):
    reference, observed, indices, origin_ns = native_prefix(root, case)
    sites = [inspect_site(q, reference, observed, ranker) for q in case["queries"]]
    a, b = sites
    if set(a["ordered_target_indices"]) & set(b["ordered_target_indices"]) or coverage._tag(root / case["xtc"]) != case["xtc_stat"]:
        raise ValueError("site intervention failed or source changed during read")
    swap = {}
    for bank in BANKS:
        first, second = (s["choices"][bank] for s in sites)
        swap[bank] = dict(aux_support_changed=set(first["aux_indices"]) != set(second["aux_indices"]),
                          operator_changed=first["operator"] != second["operator"], name_changed=first["name"] != second["name"])
    return dict(record={k: case[k] for k in ("system", "cluster", "track", "replica")}, native_frames=indices,
                observed_start_ns=origin_ns, observed_end_ns=origin_ns+2, sites=sites, swapped=swap)


def legacy_regression(root, ranker):
    # Re-deploy the historical learned ranker and compare the full existing
    # per-task audit record to its saved pre-change readout on all six prefixes.
    args = Namespace(**{name: BASE / stem for name, stem in STEMS.items()})
    cases, protocol, *_ = joint.load_inputs(args)
    indexed = {controls._case_key(case): (case, registered) for case, _, registered in cases}
    results = []
    for original in read(PRIOR)["results"]:
        new = legacy.audit_prefix(root, *indexed[controls._case_key(original["record"])], protocol, original, ranker)
        if json.dumps(new["tasks"], sort_keys=True) != json.dumps(original["tasks"], sort_keys=True):
            raise ValueError("multi-residue or global projector regression")
        results.append(dict(record=new["record"], origin=new["origin"], identical_tasks=[q["family"] for q in new["tasks"]]))
    return results


def summarize(rows):
    result = {}
    for track in ROLES:
        cases = [r for r in rows if r["record"]["track"] == track]
        sites = [s for r in cases for s in r["sites"]]
        metrics = {}
        for bank in BANKS:
            metrics[bank] = dict(choices=dict(Counter(s["choices"][bank]["name"] for s in sites)),
                optional_choices=dict(Counter(s["choices"][bank]["optional_stop"] for s in sites)),
                candidates_per_site=dict(Counter(len(s["allowed"][bank]) for s in sites)),
                distinct_swap_aux_support=sum(r["swapped"][bank]["aux_support_changed"] for r in cases),
                distinct_swap_operator=sum(r["swapped"][bank]["operator_changed"] for r in cases),
                distinct_swap_name=sum(r["swapped"][bank]["name_changed"] for r in cases),
                max_alias_delta=max(s["choices"][bank]["max_alias_delta"] for s in sites),
                deployment_s=sum(s["choices"][bank]["project_s"] for s in sites))
        result[track] = dict(cases=len(cases), queries=len(sites), mapped_frames=21*len(sites),
            candidates=sum(len(s["candidates"]) for s in sites), banks=metrics,
            max_target_error_rad=max(s["target_error_rad"] for s in sites),
            max_aux_error_by_operator={op: max(c["native_error"] for s in sites for c in s["candidates"].values()
                                              if c["operator"] == op) for op in ("distance", "angle", "soft_contact")})
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "run"))
    parser.add_argument("--out", type=Path, default=BASE/"atlas_chi1_projector_v1")
    args = parser.parse_args()
    config, raw, summary, failure = [args.out.with_suffix(s) for s in (".config.json", ".raw.json.gz", ".summary.json", ".failure.json")]
    cases, rankers, parents = sources()
    sources_now = {n: sha(n) for n in CODE}
    if args.mode == "freeze":
        if any(p.exists() for p in (config, raw, summary, failure)):
            raise FileExistsError(args.out)
        coverage._write(config, dict(schema="prism-atlas-chi1-projector-geometry-v1", parents=parents,
            code_sha256=sources_now, code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            cohort=ROLES, sites="both named frozen T03 quartets per development case; first 21 samples only, irrespective of basin",
            observation=dict(width=21, stride_ns=.1, span_ns=2), task=dict(type="path", horizon_ns=5., unit="rad"),
            trained_on=["T02","T04","T11"], new_fit=False, ranker="corrected warm/static, 30 R1 clusters",
            checks=["ordered named atoms", "MDTraj dihedral/angle/distance; sigmoid of native distance for contact",
                    "topology-position alias", "same-prefix site intervention", "dimension-one budget", "optional STOP",
                    "same-endpoint distance comparator to each typed extension", "historical native 18-description regression"],
            deterministic=True, draws=0, seeds=[], banks=BANKS))
        return
    registration = read(config)
    if registration["parents"] != parents or registration["code_sha256"] != sources_now or any(p.exists() for p in (raw, summary, failure)):
        raise ValueError("registration changed or output exists")
    root = Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
    began = time.perf_counter()
    rows = []
    try:
        ranker = restore_ranker(rankers["static"])
        for case in cases:
            rows.append(inspect_case(root, case, ranker))
        checked = legacy_regression(root, restore_ranker(rankers["learned"]))
        with gzip.open(raw, "wt") as f:
            json.dump(dict(config_sha256=sha(config), rows=rows, legacy_regression=checked), f, allow_nan=False)
        coverage._write(summary, dict(config_sha256=sha(config), raw_sha256=sha(raw), tracks=summarize(rows),
            legacy_unchanged=sum(len(r["identical_tasks"]) for r in checked), failures=[], elapsed_s=time.perf_counter()-began))
    except Exception as exc:
        coverage._write(failure, dict(error=repr(exc), completed_prefixes=len(rows), elapsed_s=time.perf_counter()-began))
        raise
    print(summary, sha(summary))


if __name__ == "__main__":
    main()
