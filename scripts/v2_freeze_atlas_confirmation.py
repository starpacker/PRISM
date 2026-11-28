"""Freeze a source-disjoint ATLAS confirmation roster using static records only."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import tomllib

from scipy.cluster.hierarchy import DisjointSet
import mdtraj as md

from scripts import v2_audit_mdgen_atlas_overlap as mdgen
from scripts import v2_benchmark_atlas_rotamer as rot
from scripts import v2_benchmark_fastfolding_transfer as folding
from scripts import v2_benchmark_mdcath_t07 as md_registry
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_mdcath_t07_unseen_expansion as prior
from scripts.v2_replay_t03_taskspec import dsl

BASE=coverage.DEST
CANON=Path("data/splits/global_canonical.json")
SEED=20270104


def select(rows, used, fastfold_hashes, public):
    """An entire source-connected component is quarantined when any member is ineligible."""
    components=DisjointSet()
    for r in rows:
        keys=(("cluster",r["cluster"]),("pdb",r["system"][:4].lower()),("sequence",r["seq_hash"]))
        for k in keys:
            components.add(k)
        for k in keys[1:]:
            components.merge(keys[0],k)
    by=defaultdict(list)
    for r in rows:
        by[components[("cluster",r["cluster"])]].append(r)
    selected=[]
    counts=Counter()
    for group in by.values():
        targets=[r for r in group if r["dataset"]=="ATLAS" and r["split"]=="test"]
        if not targets:
            continue
        counts["components_with_atlas_test"]+=1
        if any(r["split"]!="test" for r in group):
            counts["protected_crosssplit"]+=1
            continue
        if any(r["cluster"] in used for r in group):
            counts["protected_project_exposure"]+=1
            continue
        if any(r["seq_hash"] in fastfold_hashes for r in group):
            counts["protected_fastfolding_identity"]+=1
            continue
        targets.sort(key=lambda r:sha256(f"{SEED}:{r['system']}".encode()).digest())
        selected.append(dict(targets[0], component_clusters=sorted({r["cluster"] for r in group}),
            component_accessions=sorted({r["system"][:4].lower() for r in group}),
            members=sorted((r["dataset"],r["system"]) for r in group),
            mdgen_component_training_or_validation=any(r["dataset"]=="ATLAS" and r["system"] in public for r in group)))
    counts["candidates_before_local_homology_screen"]=len(selected)
    return sorted(selected,key=lambda r:r["system"]),dict(counts)


def exposure(rows):
    sources={}
    used,_,counts=prior.exclusions(rows,sources)
    known=defaultdict(set)
    for r in rows:
        known[r["system"].lower()].add(r["cluster"])
    # Inspect identifiers in historical result archives, including IDs appearing as dictionary keys.
    # Numeric outcomes are never parsed or used. The canonical inventory is not an outcome archive.
    names=re.compile(rb"(?<![A-Za-z0-9])([0-9][a-z0-9]{3}(?:_[a-z0-9]+|[a-z0-9]{3}))(?![A-Za-z0-9])", re.I)
    files=sorted(set(Path("results").glob("*.json")) | set(Path("data/manifests").glob("*.json*")))
    for p in files:
        raw=p.read_bytes()
        hits=set()
        for value in names.findall(raw):
            hits.update(known.get(value.decode().lower(),()))
        sources[str(p)]=sha256(raw).hexdigest()
        counts[str(p)]=len(hits)
        used.update(hits)
    for name in ("atlas_cluster_scaling_v1/config.json","mdcath_t07_unseen_expansion_v1.config.json",
                 "atlas_external_expansion_v1/config.json"):
        p=BASE/name
        found=set(prior.registered_groups(json.loads(p.read_bytes())))
        if not found:
            raise ValueError("missing newer non-test source registration")
        used.update(found)
        counts[name]=len(found)
        sources[str(p)]=coverage._digest(p)
    return used,sources,counts


def freeze():
    settings=tomllib.loads(Path("configs/local.toml").read_text())
    root=Path(settings["paths"]["atlas"])
    rows=json.loads(CANON.read_bytes())["systems"]
    atlas={r["system"]:r for r in rows if r["dataset"]=="ATLAS"}
    used,sources,inventories=exposure(rows)
    public=set()
    for split in ("train","val"):
        members,path,digest=mdgen.read_public_split(Path("/liuyutian/Aevum/third_party/mdgen"),split,atlas)
        public.update(members)
        sources[mdgen.UPSTREAM+":"+path]=digest
    folding_config=BASE/"fastfolding_t01_atlas_transfer_v1.config.json"
    fold_hashes=set(json.loads(folding_config.read_bytes())["static_sequence_screen"]["folding_sequence_sha256"].values())
    selected,counts=select(rows,used,fold_hashes,public)
    lookup={r["system"]:r for r in rows if r["dataset"]=="ATLAS"}
    check=[]
    for c in selected:
        for dataset,name in c["members"]:
            if dataset=="ATLAS":
                pdb=Path(name)/(name+".pdb")
                check.append(dict(system=name,seq_hash=lookup[name]["seq_hash"],pdb=str(pdb),pdb_sha256=coverage._digest(root/pdb)))
    fastfold=json.loads(folding.FOLDING.with_suffix(".config.json").read_bytes())
    accepted,overlap=folding.screen_training(check,root,fastfold["runs"],settings["groups"])
    allowed={r["system"] for r in accepted}
    cases=[]
    excluded=[]
    for r in selected:
        if any(dataset=="ATLAS" and name not in allowed for dataset,name in r["members"]):
            excluded.append(r["system"])
            continue
        system=r["system"]
        pdb=Path(system)/(system+".pdb")
        case=dict(r,pdb=str(pdb),pdb_sha256=coverage._digest(root/pdb), static_failures=[])
        for replica in (1,2,3):
            path=Path(system)/f"{system}_prod_R{replica}_fit.xtc"
            file=root/path
            # Only metadata; do not open any native confirmation trajectory.
            case.setdefault("native_sources",[]).append(dict(replica=replica,path=str(path),
                stat=coverage._tag(file) if file.is_file() else None))
        try:
            ref=md.load_pdb(str(root/pdb))
            if ref.n_frames!=1:
                raise ValueError("static topology unexpectedly contains multiple coordinate frames")
            case["local_tasks"]=coverage.build_queries(ref)
            case["sidechain_tasks"]=[dsl(q) for q in rot.native_queries(root,case)]
        except (ValueError,IndexError,KeyError,OSError) as exc:
            case["static_failures"].append(str(exc))
        cases.append(case)
    for path in (CANON,folding_config,folding.FOLDING.with_suffix(".config.json"),
                 Path("results/benchmark/atlas_multitask_protocol_v1.config.json"),
                 Path(rot.__file__),Path(prior.__file__),Path(md_registry.__file__),Path(__file__)):
        sources[str(path)]=coverage._digest(path)
    return dict(schema="prism-atlas-prospective-source-components-v1",selection_seed=SEED,
        commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),inputs=sources,
        sources_checked=inventories,counts=counts,fastfolding_screen=overlap,excluded_local_homology=excluded,
        primary_replica=1,paired_replica_ids=[2,3],cases=cases,
        cohort="all eligible canonical-test source components; one predetermined ATLAS representative per component",
        exclusion="transitive closure over global canonical sequence group, identical sequence and four-character PDB accession in both datasets; exclude non-test, registered historical/previously used sources, and potentially homologous FastFolding domains",
        external_protocol="MDGen training/validation overlap is labeled at the component level; exclude these components only for claims of independent external-model transfer",
        observation="only approved static PDB, historical ID records, and filesystem stat; no confirmation XTC coordinate, event, score or threshold inspected",
        task_rules="frozen original 0.1 ns clock, 21 observed frames and 50 future frames, unchanged local and chi1 eligibility, published three-task query assignment and Rg rule; evaluate per family and identify common-origin denominator separately",
        future_gate="hash candidate model, strong comparators, primary contrasts and statistics and run deployment replay on development before opening any confirmation frame")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    result=freeze()
    coverage._write(args.out,result)
    print(result["counts"],"sealed",len(result["cases"]),"XTC opened 0",flush=True)
