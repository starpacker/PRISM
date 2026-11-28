"""Register further unexposed ATLAS development clusters outside MDGen's public fit splits."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import tomllib
import traceback

from Bio.SeqUtils import seq1
import mdtraj as md
import numpy as np

from scripts import v2_audit_mdgen_atlas_overlap as overlap
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_mdcath_t07_unseen_expansion as unseen
from scripts import v2_register_atlas_multitask as joint
from scripts import v2_register_mdgen_atlas_anchors as anchors


BASE = Path("results/benchmark")
CANONICAL = Path(overlap.SPLIT_PATH)
REGISTRY = BASE / "atlas_multitask_protocol_v1.config.json"
REPO = Path("/liuyutian/Aevum/third_party/mdgen")


def selected(canonical, outside, used_clusters, used_accessions):
    candidates = sorted((r for r in canonical if r["dataset"]=="ATLAS" and r["split"]=="validation"
                         and r["system"] in outside), key=lambda r:(r["cluster"],r["system"]))
    rows, groups, accessions = [], set(used_clusters), set(used_accessions)
    for row in candidates:
        accession = row["system"][:4].lower()
        if row["cluster"] in groups or accession in accessions:
            continue
        rows.append(row)
        groups.add(row["cluster"])
        accessions.add(accession)
    return rows


def freeze(root):
    canonical = json.loads(CANONICAL.read_bytes())["systems"]
    parent = {str(p):coverage._digest(p) for p in (CANONICAL,REGISTRY)}
    old_groups, old_accessions, _ = unseen.exclusions(canonical,parent)
    # Also screen this turn's separate mdCATH development population across sources.
    recent_path = BASE/"mdcath_t07_unseen_expansion_v1.config.json"
    recent = set(unseen.registered_groups(json.loads(recent_path.read_bytes())))
    if not recent:
        raise ValueError("missing new mdCATH development provenance")
    parent[str(recent_path)] = coverage._digest(recent_path)
    old_groups.update(recent)
    old_accessions.update(r["system"][:4].lower() for r in canonical if r["cluster"] in recent)
    atlas = {r["system"]:r for r in canonical if r["dataset"]=="ATLAS"}
    systems, groups = {}, {}
    for name in ("train","val","test"):
        systems[name],path,digest = overlap.read_public_split(REPO,name,atlas)
        parent[f"{overlap.UPSTREAM}:{path}"] = digest
        groups[name] = {atlas[s]["cluster"] for s in systems[name]}
    eligible = {s for s,r in atlas.items() if overlap.classify(s,r["cluster"],systems,groups)=="outside_published_train_val_clusters"}
    cases, failures = [], []
    for r in selected(canonical,eligible,old_groups,old_accessions):
        system = r["system"]
        try:
            pdb = root/system/f"{system}.pdb"
            xtc = root/system/f"{system}_prod_R1_fit.xtc"
            ref = md.load_pdb(str(pdb))
            seq = "".join(seq1(res.name) for res in ref.topology.residues)
            if ref.n_frames != 1 or sha256(seq.encode()).hexdigest()!=r["seq_hash"]:
                raise ValueError("static source sequence differs")
            queries = coverage.build_queries(ref)
            if {q["family"] for q in queries} != {"T02","T04"}:
                raise ValueError("static topology has no query of a required local family")
            cases.append(dict(r, track="validation_protein",replica=1, queries=queries,
                         pdb=str(pdb.relative_to(root)),xtc=str(xtc.relative_to(root)),
                         pdb_sha256=coverage._digest(pdb),xtc_stat=coverage._tag(xtc)))
        except (OSError, ValueError) as exc:
            failures.append(dict(system=system,detail=str(exc)))
    return dict(schema="prism-atlas-native-cohort-extension-v1",parents=parent,source_revision=overlap.UPSTREAM,
                limits="all additional canonical validation ATLAS representatives, one per previously unused cluster and "
                       "PDB accession, outside published train and val clusters; no size, score or event filter",
                eligible_validation_before_history=sorted(s for s in eligible if atlas[s]["split"]=="validation"),
                cases=cases,static_failures=failures,window_protocol=joint.LEGACY_ID,assignment_seed=joint.QUERY_SEED,
                code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                code_sha256=coverage._digest(Path(__file__)))


def register(root, spec):
    # Original common-window eligibility and assignment are restored exactly.
    # The native generator consumes only the separately serialized origin frames.
    protocol = json.loads(REGISTRY.read_bytes())["t11_protocol"]
    table, constants_digest = anchors.atom14_table(REPO)
    results, arrays, failures = [], {}, []
    for case in spec["cases"]:
        try:
            local = coverage._case_coverage(root,case,dict(stride_ns=protocol["stride_ns"]))
            global_row = joint.register_case((root,case,local,protocol,None))
            common = [row["origin"] for row in global_row["risk"] if row["tasks"]]
            entry = dict(system=case["system"],cluster=case["cluster"],replica=1,n_residues=case["n_residues"],
                         common_origins=common,t11=global_row,local=local)
            results.append(entry)
            if common:
                try:
                    arrays[case["system"]],entry["anchor"] = anchors.pack(root,case,table,common,protocol["stride_ns"])
                except (OSError, ValueError, KeyError) as exc:
                    failures.append(dict(system=case["system"],stage="atom14",detail=str(exc)))
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            failures.append(dict(system=case["system"],detail=str(exc)))
    return results,arrays,failures,constants_digest


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","register"))
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    dest=args.out
    root=Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
    if args.stage=="freeze":
        dest.mkdir(exist_ok=False,parents=True)
        coverage._write(dest/"config.json",freeze(root))
        print(dest/"config.json",coverage._digest(dest/"config.json"),flush=True)
        return
    spec=json.loads((dest/"config.json").read_bytes())
    if (spec["code_sha256"]!=coverage._digest(Path(__file__)) or spec["parents"][str(REGISTRY)]!=coverage._digest(REGISTRY)
            or (dest/"summary.json").exists() or (dest/"anchors.npz").exists()):
        raise ValueError("changed or already registered source protocol")
    start=time.perf_counter()
    try:
        rows,arrays,failures,constants_digest=register(root,spec)
        coverage._write(dest/"raw.json",dict(config_sha256=coverage._digest(dest/"config.json"),rows=rows,failures=failures))
        with (dest/"anchors.npz").open("xb") as out:
            np.savez_compressed(out,**arrays)
        totals=Counter()
        for row in rows:
            totals.update(common_origins=len(row["common_origins"]), sources=1, scoring_groups=bool(row["common_origins"]),
                          t11_events=sum(r["event_lead"] is not None for r in row["t11"]["risk"] if r["tasks"]))
        coverage._write(dest/"summary.json",dict(coverage=dict(totals),packed_origins=sum(len(v) for v in arrays.values()),failures=failures,static_failures=spec["static_failures"],
                        source_receipts={k:coverage._digest(dest/k) for k in ("config.json","raw.json","anchors.npz")},
                        origins_by_system={r["system"]:len(r["common_origins"]) for r in rows},constant_table_sha256=constants_digest,
                        wall_s=time.perf_counter()-start,external_native_rollout="pending on additional cohort"))
    except Exception:
        coverage._write(dest/"failure.json",dict(error=traceback.format_exc(),elapsed_s=time.perf_counter()-start))
        raise
    print(dest/"summary.json",dict(totals),failures,flush=True)


if __name__=="__main__":
    main()
