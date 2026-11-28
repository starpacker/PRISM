"""Pack the non-overlapping ATLAS query origins as native single-frame MDGen inputs."""

from argparse import ArgumentParser
import ast
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tomllib
import traceback

import numpy as np

from prism import data
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_audit_mdgen_atlas_overlap import UPSTREAM


def atom14_table(repo):
    source = subprocess.check_output(["git", "-C", str(repo), "show", f"{UPSTREAM}:mdgen/residue_constants.py"])
    table = next(ast.literal_eval(node.value) for node in ast.parse(source).body if isinstance(node, ast.Assign)
                 and any(isinstance(key, ast.Name) and key.id == "restype_name_to_atom14_names" for key in node.targets))
    return table, sha256(source).hexdigest()


def pack(root, case, atom_names_by_residue, origins, stride_ns):
    pdb = root / Path(case["xtc"]).parent / f"{case['system']}.pdb"
    replica = data.inspect_atlas(pdb, case["replica"])
    if coverage._digest(pdb) != case["pdb_sha256"] or coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("frozen source changed before native anchor extraction")
    source_stride = round(stride_ns/replica.dt_ns)
    if not np.isclose(stride_ns, replica.dt_ns*source_stride, rtol=0, atol=1e-10):
        raise ValueError("registered origins are not on the native trajectory grid")
    topology = data.atlas_topology(pdb)
    indices = np.full((topology.n_residues, 14), -1, dtype=int)
    for i, residue in enumerate(topology.residues):
        named = {a.name: a.index for a in residue.atoms}
        names = atom_names_by_residue[residue.name]
        if len(named) != residue.n_atoms or len(names) != 14 or names[1] != "CA":
            raise ValueError("source topology cannot bind unique MDGen Atom14 slots")
        indices[i] = [named[name] if name else -1 for name in names]
    present = indices >= 0
    sampled = data.read_sample(replica, np.asarray(origins, dtype=int)*source_stride)
    coordinates = sampled.xyz_nm[:, indices[present], :]
    result = np.zeros((len(origins), topology.n_residues, 14, 3), dtype=np.float16)
    result[:, present] = coordinates * 10.0
    if not np.isfinite(result).all() or coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("encoded anchor values or source fingerprint are invalid")
    max_error = float(np.max(np.abs(result[:, present].astype(float) / 10.0 - coordinates)))
    metadata = dict(system=case["system"], replica=case["replica"], cluster=case["cluster"], origins=origins,
                    source_dt_ns=replica.dt_ns, retained_history_frames=1, shape=result.shape,
                    mapped_heavy_atoms=int(present.sum()), max_coordinate_error_nm=max_error,
                    anchor_sha256=sha256(result.tobytes()).hexdigest())
    return result, metadata


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("protocol", "overlap", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--mdgen-repo", type=Path, default=Path("/liuyutian/Aevum/third_party/mdgen"))
    args = parser.parse_args()
    config, coverage_path = (args.protocol.with_suffix(f".{p}.json") for p in ("config", "coverage"))
    out = {key: args.out.with_suffix(f".{ext}") for key, ext in (("config", "config.json"), ("raw", "anchors.npz"),
           ("summary", "summary.json"), ("failure", "failure.json"))}
    if any(path.exists() for path in out.values()):
        raise FileExistsError(args.out)
    c, rows, overlap = (json.loads(path.read_bytes()) for path in (config, coverage_path, args.overlap))
    parents = {str(p): coverage._digest(p) for p in (config, coverage_path, args.overlap)}
    if (rows["config_sha256"] != parents[str(config)] or rows["failures"] or overlap["upstream_commit"] != UPSTREAM
            or any(overlap["parents"].get(str(p)) != parents[str(p)] for p in (config, coverage_path))):
        raise ValueError("MDGen anchor selection requires the published overlap audit of this cohort")
    admitted = {r["system"] for r in overlap["rows"] if r["track"] == "validation_protein"
                and r["overlap"] == "outside_published_train_val_clusters" and r["common_origins"] > 0}
    matched = [(case, [w["origin"] for w in row["risk"] if w["tasks"]])
               for case, row in zip(c["cases"], rows["rows"], strict=True)
               if case["track"] == "validation_protein" and case["system"] in admitted]
    table, constants_sha = atom14_table(args.mdgen_repo)
    scope = [{"system": case["system"], "replica": case["replica"], "origins": origins} for case, origins in matched]
    stride = c["t11_protocol"]["stride_ns"]
    coverage._write(out["config"], dict(schema="prism-mdgen-atlas-anchor-v1", parents=parents, selection=scope,
        upstream_commit=UPSTREAM, rc_sha256=constants_sha, native_stride_ns=overlap["native_stride_ns"],
        source_evaluation_stride_ns=stride, history_frames=1, representation="Atom14 float16 Angstrom",
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        code_sha256=coverage._digest(Path(__file__).resolve())))
    digest = coverage._digest(out["config"])
    root = Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
    try:
        arrays, results = {}, []
        for case, origins in matched:
            arr, entry = pack(root, case, table, origins, stride)
            arrays[case["system"]] = arr
            results.append(entry)
        if sum(len(result["origins"]) for result in results) != overlap["common_origins"]["validation_protein"]["outside_published_train_val_clusters"]:
            raise ValueError("native anchors do not cover the overlap-screened registry")
        with out["raw"].open("xb") as f:
            np.savez_compressed(f, **arrays)
        coverage._write(out["summary"], dict(config_sha256=digest, archive_sha256=coverage._digest(out["raw"]),
            results=results, failures=[], status="native anchors packed; external rollout pending"))
    except Exception:
        coverage._write(out["failure"], dict(config_sha256=digest, error=traceback.format_exc()))
        raise
    print(out["summary"], coverage._digest(out["summary"]), sum(len(r["origins"]) for r in results), "native anchors", flush=True)


if __name__ == "__main__":
    main()
