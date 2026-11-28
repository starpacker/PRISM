"""Inventory local CLN025 trajectory lineage and clock coverage without reading event labels."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import time

import mdtraj as md
import numpy as np

from prism.v2.fastfolding_audit import verify_clock
from scripts import v2_benchmark_task_coverage as audit

BASE = Path("/liuyutian")
FOLDING = BASE / "folddata/FastFolding"
FEATURES = BASE / "folddata/preprocessed"
AEVUM = BASE / "Aevum"
DERIVED = BASE / "weiyan/set/CLN025"
ROOT_NAMES = ("folding", "Physloom", "BFM", "weiyan", "Aevum", "protein_jepa", "protein_jepa_frame",
              "mdgen_run", "mdgen_src", "PRISM", "ctmp", "tmp", "tmp2", "results", "codex_repo")
FORMATS = ("xtc", "dcd", "trr", "nc", "dtr", "tng", "h5")
PRUNED = (".git", ".venv", "node_modules", "datasets", "weights", ".cache")
ALIASES = r"cln025|chignolin|5awl|2rvd|1uao"
SEQ = "YYDPETGTWY"


def file_record(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=audit._digest(path))


def discover_named():
    cmd = ["rg", "--files", "--hidden", "--no-ignore"]
    for ext in FORMATS:
        cmd.extend(["-g", f"*.{ext}"])
    for directory in PRUNED:
        cmd.extend(["-g", f"!**/{directory}/**"])
    cmd.extend(str(BASE/name) for name in ROOT_NAMES)
    names = subprocess.check_output(cmd, text=True).splitlines()
    return sorted(Path(name) for name in names if re.search(ALIASES, name, re.IGNORECASE))


def physical_branch(path, history, horizons):
    root = path.parent
    manifest = root / "manifest.json"
    config = json.loads(manifest.read_bytes())
    files = {name: file_record(root/name) for name in ("input.pdb", "topology.pdb", "times_ns.npy", "trajectory.xtc")}
    supplied = config.get("file_sha256", {})
    if config["input_sha256"] != files["input.pdb"]["sha256"] or any(
            name in supplied and supplied[name] != row["sha256"] for name,row in files.items()):
        raise ValueError("physical simulation file and manifest disagree")
    topology = md.load_topology(str(root / "topology.pdb"))
    sequence = "".join(r.code for r in topology.residues if r.is_protein)
    if sequence != SEQ:
        raise ValueError("a named physical simulation has another sequence")
    with md.open(str(path)) as handle:
        _, times, steps, _ = handle.read(atom_indices=[0])
    saved = np.load(root/"times_ns.npy", allow_pickle=False)
    timing = verify_clock(times/1000, steps, saved, config["step_fs"]*config["report_every"]/1e6, config["report_every"])
    length = timing["last_time_ns"] - timing["first_time_ns"]
    return dict(manifest=file_record(manifest), files=files, clock=timing, sequence=sequence, temperature_K=config["temperature_k"],
                source_input_sha256=config["input_sha256"], velocity_seed=config["seeds"]["velocities"],
                frame_zero=config["frame_zero"], force_field=config["force_field_files"], ensemble=config["ensemble"],
                future_available_after_history_ns=max(0., length-history),
                complete_for_requested_horizons={str(h): length+1e-9 >= history+h for h in horizons})


def selected_trajectory(path):
    index_path = DERIVED / ("expand_path_5000_frames.txt" if "_5000" in path.name else "raw_path_CLN025-0-protein.txt")
    index = [Path(row) for row in index_path.read_text().splitlines() if row.strip()]
    parents = sorted({row.parent.parent.name for row in index})
    positions = np.asarray([int(re.fullmatch(r"CLN025-0-protein_frame(\d+)\.pdb", row.name)[1]) for row in index])
    with md.open(str(path)) as handle:
        _, times, steps, _ = handle.read(atom_indices=[0])
    if len(times) != len(index) or parents != ["CLN025-0-protein"]:
        raise ValueError("the derived selection has unaccounted source indices")
    return dict(file=file_record(path), source_index=file_record(index_path), assembly=file_record(DERIVED/"traj.py"),
                identity="selection from registered CLN025-0-protein",
                frames=len(index), distinct_source_frames=int(len(np.unique(positions))), mother_directories=parents,
                nonconsecutive_source_steps=int(np.count_nonzero(np.diff(positions)!=1)),
                first_source_frame=int(positions.min()), last_source_frame=int(positions.max()),
                distinct_xtc_timestamps=len(np.unique(times)), distinct_xtc_steps=len(np.unique(steps)))


def check_sources(cfg, inputs):
    candidate_sets = {"physical": [], "selection": [], "model_output": [], "unclassified": []}
    for path in discover_named():
        if path.is_relative_to(AEVUM/"data/openmm") or path.is_relative_to(AEVUM/"data/reference"):
            candidate_sets["physical"].append(physical_branch(path, cfg["history_ns"], cfg["screen_horizons_ns"]))
        elif path.parent == DERIVED:
            candidate_sets["selection"].append(selected_trajectory(path))
        elif any(path.is_relative_to(AEVUM/d) for d in ("data/raw", "data/normalized", "logs/part3_matrix")):
            candidate_sets["model_output"].append(str(path))
        else:
            candidate_sets["unclassified"].append(str(path))
    if candidate_sets["unclassified"]:
        raise ValueError(f"unclassified trajectory candidates require a lineage audit: {candidate_sets['unclassified']}")
    original = []
    for parent in sorted(FOLDING.glob("*-protein")):
        pdb = parent / f"{parent.name}_ref.pdb"
        sequences = md.load_topology(str(pdb)).to_fasta()
        original.append(dict(directory=parent.name, topology=file_record(pdb), sequences=sequences, exact_match=sequences==[SEQ]))
    matching = [row["directory"] for row in original if row["exact_match"]]
    if matching != ["CLN025-0-protein"]:
        raise ValueError("the original source census found another matching mother; register it before observing endpoints")
    identity = sha256(SEQ.encode()).hexdigest()
    canonical = json.loads(inputs["canonical"].read_bytes())["systems"]
    same_seq = [dict(dataset=r["dataset"], system=r["system"]) for r in canonical if r["seq_hash"]==identity]
    if same_seq:
        raise ValueError("the topology index found a matching protein requiring protocol review")
    earlier = json.loads(inputs["long"].read_bytes())
    alias_checks = []
    for example in earlier["alias_duplicate_evidence"]:
        digests = [file_record(Path(rec["path"])) for rec in example["alias_file_records"]]
        if [rec["sha256"] for rec in digests] != [rec["sha256"] for rec in example["alias_file_records"]]:
            raise ValueError("clock-sidecar alias anchors changed")
        alias_checks.append(dict(raw_frame=example["raw_index"], aliases=digests))
    branches = candidate_sets["physical"]
    complete = [r for r in branches if any(r["complete_for_requested_horizons"].values())]
    if complete:
        raise ValueError("an additional branch passed the duration screen; freeze its eligible origins before reading labels")
    return dict(
        original_topologies=original, exact_sequence_mothers=matching,
        feature_folders=sorted(str(p) for source in FEATURES.glob("preprocessed_Fastfolding*") if source.is_dir()
                               for p in source.glob("*CLN025*") if p.is_dir()),
        clock_aliases=earlier["clock_aliases"], alias_duplicate_anchors=alias_checks,
        historical_archive_mounted=Path("/gpfs/share/home/2201111701/MujieLin/MDdata/DE_Shaw_protein_folding/chignolin").is_dir(),
        indexed_other_datasets=dict(source=file_record(inputs["canonical"]), indexed=Counter(r["dataset"] for r in canonical),
                                    lookup_sequence_sha256=identity, exact_sequence_matches=same_seq),
        candidates=candidate_sets, independent_velocity_seeds=len({r["velocity_seed"] for r in branches}),
        distinct_openmm_input_structures=len({r["source_input_sha256"] for r in branches}),
        additional_eligible_mothers=0, additional_hairpin_windows_evaluated=0, formal_T17_T18_status="coverage_unestablished",
        next_requirements=["Independent time-stamped CLN025 sources with topology, unique source identities and initial conditions.",
            "The 2 ns history needs at least 22 ns including the 20 ns historical candidate event. "
            "A 100 ns T17 forecast requires at least 102 ns and enough transitions in disjoint training sources for horizon selection.",
            "Freeze T18 subevent definitions, basin exits and entrances, atom mappings and the time range on training paths, "
            "then count eligible transition paths on separate mothers."])



def crosscheck_simulation_inputs(prefix):
    """Check every registered simulation start, including systems without name aliases."""
    summary = prefix.with_suffix(".summary.json")
    archive = json.loads(summary.read_bytes())
    known = {r["manifest"]["path"] for r in archive["candidates"]["physical"]}
    matches, inputs = [], []
    roots = tuple(AEVUM/"data"/name for name in ("reference", "openmm"))
    manifests = sorted(p for root in roots for p in root.rglob("manifest.json"))
    for manifest in manifests:
        config = json.loads(manifest.read_bytes())
        pdb = manifest.with_name("input.pdb")
        digest = audit._digest(pdb)
        if digest != config["input_sha256"]:
            raise ValueError("simulation input disagrees with the run manifest")
        sequences = md.load_topology(str(pdb)).to_fasta()
        if SEQ in sequences:
            matches.append(str(manifest))
        inputs.append(dict(manifest=str(manifest), manifest_sha256=audit._digest(manifest),
                           input_sha256=digest, sequence_sha256=[sha256(s.encode()).hexdigest() for s in sequences]))
    if set(matches) != known:
        raise ValueError("additional physical starts found; review their trajectories before admitting windows")
    output = prefix.with_suffix(".input-index.json")
    audit._write(output, dict(parent=file_record(summary), roots=list(map(str, roots)), target=SEQ,
                             source=file_record(Path(__file__).resolve()), inputs=inputs, matches=matches))
    print(output, len(inputs), "simulation manifests", len(matches), "matching starts", flush=True)

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--crosscheck-simulation-inputs", action="store_true")
    args = parser.parse_args()
    if args.crosscheck_simulation_inputs:
        crosscheck_simulation_inputs(args.out)
        return
    config = args.out.with_suffix(".config.json")
    result = args.out.with_suffix(".summary.json")
    if config.exists() or result.exists():
        raise FileExistsError(args.out)
    base = audit.DEST
    inputs = dict(canonical=audit.ROOT/"data/splits/global_canonical.json", long=base/"fastfolding_cln025_long_v1.config.json",
        earlier=base/"fastfolding_readiness.json", timed=base/"fastfolding_cln025_long_v1.summary.json",
        t01=base/"fastfolding_t01_expanded_v1/fastfolding_t01_linked_native_v1.summary.json",
        design=audit.ROOT/"PRISM_Research_Design_v2.0.md", tasks=audit.ROOT/"prism/v2/registry.py")
    long_protocol = json.loads(inputs["long"].read_bytes())
    cfg = dict(schema="prism-fastfolding-cln025-source-screen-v1", sequence=SEQ,
        history_ns=long_protocol["observation_ns"],
        screen_horizons_ns=[long_protocol["event_definition_primary_horizon_ns"], long_protocol["additional_coverage_horizon_ns"]],
        scope="index original source PDBs, local aliases, sequence registry, named archived simulation and model trajectory paths",
        roots=[str(BASE/p) for p in ROOT_NAMES], pruned_directory_names=PRUNED, filename_extensions=FORMATS, alias_pattern=ALIASES,
        local_only=True, selection="use provenance, sequence, and clocks before reading event data; skip previous 8 and 42 windows",
        parents={k:file_record(p) for k,p in inputs.items()}, source=file_record(Path(__file__).resolve()),
        code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    audit._write(config, cfg)
    start = time.perf_counter()
    out = check_sources(cfg, inputs)
    audit._write(result, dict(config_sha256=audit._digest(config), elapsed_s=time.perf_counter()-start, **out))
    print(result, out["exact_sequence_mothers"], len(out["candidates"]["physical"]), "audited simulation branches", flush=True)


if __name__ == "__main__":
    main()
