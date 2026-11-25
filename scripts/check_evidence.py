"""Cross-check results, recorded inputs, and the pilot split before reporting."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from scripts.audit_data import dump


def read(path):
    return json.loads(Path(path).read_text())


def verify_hash(path, reference):
    if sha256(Path(path).read_bytes()).hexdigest() != reference:
        raise ValueError(f"checksum mismatch for {path}")


def verify_commit(commit):
    subprocess.run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], check=True)


def check():
    manifest = Path("data/manifests/smoke.jsonl")
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    assert Counter(r["dataset"] for r in rows) == {"ATLAS": 36, "mdCATH": 60}
    assert all(r["sampled_frame_count"] == 17 and r["checked_max_bond_nm"] <= .30 for r in rows)
    audit = read("results/M0_audit_summary.json")
    assert not audit["errors"]
    verify_hash(manifest, audit["manifest_sha256"])
    split = read("data/splits/global_canonical.json")
    by_system = {(r["dataset"], r["system"]): r["cluster"] for r in split["systems"]}
    by_cluster = defaultdict(set)
    by_pdb = defaultdict(set)
    for r in split["systems"]:
        by_cluster[r["cluster"]].add(r["split"])
        by_pdb[r["system"][:4].lower()].add(r["split"])
    assert all(len(s) == 1 for s in by_cluster.values())
    assert all(len(s) == 1 for s in by_pdb.values())
    smoke_clusters = defaultdict(set)
    for r in read("data/splits/smoke.json"):
        smoke_clusters[by_system[r["dataset"], r["system"]]].add(r["split"])
    assert all(len(s) == 1 for s in smoke_clusters.values())

    e0 = read("results/M0_e0.json")
    assert len(e0["traces"]) == 8
    verify_hash(manifest, e0["manifest_sha256"])
    for trace in e0["traces"].values():
        assert trace["test_replicate"] not in trace["training_replicas"]
        for init, future in zip(trace["initial_frame_indices"], trace["evaluation_frame_indices"], strict=True):
            assert max(init) < min(future)
    external = {"mdgen": ("output_sha256", "prism_commit"),
                "bioemu2": ("raw_output_sha256", "prism_commit"),
                "confrover": ("output_sha256", "prism_commit")}
    for name, (digest, code_version) in external.items():
        report = read(f"results/M0_{name}.json")
        assert report["status"] == "generated"
        verify_hash(f"results/M0_{name}.npz", report[digest])
        verify_commit(report[code_version])

    gaussian = read("results/M1_gaussian_summary.json")
    assert len(gaussian["cross_task"]) == 720
    assert max(r["max_relative_error"] for r in gaussian["empirical_validation"]) < .1
    assert len(Path("results/M1_gaussian_candidates.csv").read_text().splitlines()) == 30241
    nonlinear = read("results/M1_nonlinear.json")
    assert len(nonlinear["rows"]) == 5760 and {r["split"] for r in nonlinear["rows"]} == {"validation", "test"}
    assert len(read("results/M1_native_spib.json")["output_states"]) >= 2

    m2 = read("results/M2_atlas_pilot.json")
    assert len({r["system"] for r in m2["results"]}) == 12
    assert sum("validation" in r for r in m2["results"]) == 408
    assert sum("method" in r for r in m2["results"]) == 2160
    verify_hash(manifest, m2["manifest_sha256"])
    assert len(read("results/M2_reference_replica_floor.json")["rows"]) == 60
    assert len(read("results/M2_full_atom_smoke.json")["rows"]) == 20
    assert len(read("results/M2_cg_ae_mapping.json")["results"]) == 16
    assert read("results/M2_native_spib.json")["results"]
    assert {r["method"] for r in read("results/M2_latent_pilot.json")["results"]} == {
        "pca", "tica", "vamp", "local_spib_reconstruction", "task_spib_adaptation"}

    m3 = read("results/M3_prism_atlas.json")
    assert len(m3["heldout"]) == 1440
    assert len({(r["K"], r["H"]) for r in m3["heldout"] if r["method"] == "joint"}) == 4
    assert all(3 * r["K"] * r["H"] <= r["max_coordinate_scalars"] for r in m3["heldout"])
    grouped = [{by_system["ATLAS", p] for p in m3[key]} for key in ("training_systems", "test_systems")]
    assert not grouped[0] & grouped[1]
    verify_hash(m3["checkpoint"], m3["checkpoint_sha256"])
    verify_hash("data/splits/smoke.json", m3["split_sha256"])
    for protocol, observed in (("observed", 8), ("cold", 1)):
        prefix = f"results/M3_deployment_{protocol}"
        meta = read(f"{prefix}.json")
        verify_hash(f"{prefix}.npz", meta["output_sha256"])
        with np.load(f"{prefix}.npz", allow_pickle=False) as raw:
            assert raw["bead_positions_nm"].shape == (4, 50, 8, 3)
            assert raw["initial_observed_nm"].shape[0] == observed and raw["finite"].all()
    for result in (audit, split, e0, gaussian, nonlinear, m2, m3):
        verify_commit(result["git_commit"])
    for figure in Path("figures").glob("*.pdf"):
        assert figure.read_bytes().startswith(b"%PDF-")
    summary = {"global_systems": len(split["systems"]), "global_groups": len(by_cluster),
               "global_exclusions": len(split["excluded"]), "audited_replicas": len(rows),
               "M0_e0_ATLAS_proteins": len(e0["traces"]), "M1_gaussian_candidate_rows": 30240,
               "M2_ATLAS_candidate_configurations": 408, "M3_paired_decisions": len(m3["heldout"]),
               "M3_no_budget_violations": True, "M3_disjoint_cluster_smoke_validated": True,
               "download_content_bytes": 21068}
    dump(Path("results/M0_M3_evidence_check.json"), summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    check()
