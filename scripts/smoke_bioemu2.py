"""Run two ordered transitions using one local mapped validation anchor and MSA."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import socket
import subprocess
import sys
import time


def checksum(path):
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def deny_network(event, args):
    if event == "socket.connect" and args[0].family in (socket.AF_INET, socket.AF_INET6):
        raise RuntimeError("external network is disabled for this baseline smoke test")
    if event == "socket.getaddrinfo":
        raise RuntimeError("DNS is disabled for this baseline smoke test")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mapping-audit", type=Path, required=True)
    p.add_argument("--asset-root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:1")
    args = p.parse_args()
    sys.addaudithook(deny_network)

    from bioemu2 import System, get_msa, load_model, propagate_with_embeddings
    from bioemu2.sampling import sampler_from_preset
    from bioemu2.structure.preparation import prepare_sampling_inputs
    import bioemu2
    import mdtraj
    import numpy as np
    import torch

    audit = json.loads((args.mapping_audit / "report.json").read_text())
    case = min(audit["per_protein"], key=lambda row: (row.get("n_residues", 10**9), row["protein"]))
    name = case["protein"]
    anchor = args.mapping_audit / f"{name}_anchor"
    mapping = args.mapping_audit / f"{name}_mapping"
    meta = json.loads((anchor / "metadata.json").read_text())
    mapping_report = json.loads((mapping / "report.json").read_text())
    msa = args.asset_root / meta["msa_path"]
    mapped = mapping / "mapped_anchor.npz"
    if (meta["anchor_sha256"] != checksum(anchor / "anchor.npz")
            or meta["msa_sha256"] != checksum(msa)
            or meta["anchor_sha256"] != mapping_report["source_anchor_sha256"]
            or mapping_report["mapped_anchor_sha256"] != checksum(mapped)
            or mapping_report["missing_atoms"]):
        raise ValueError("anchor provenance did not match the local mapping audit")
    device = torch.device(args.device)
    with np.load(mapped, allow_pickle=False) as data:
        system = System.from_description(proteins=[str(data["sequence"].item())])
        topology, _ = prepare_sampling_inputs(system, device=torch.device("cpu"))
        initial_nm = data["positions_angstrom"] / 10
    if initial_nm.shape != (topology.n_atoms, 3):
        raise ValueError("anchor disagrees with BioEmu2 topology")

    started = time.perf_counter()
    model = load_model(checkpoint_path=args.checkpoint, device=device, precision="bf16-mixed")
    if not model.supports_propagation:
        raise ValueError("checkpoint does not support propagation")
    embedding = model.embed(system, msa=get_msa(system, source=msa), mode="equilibrium")
    torch.cuda.synchronize(device)
    init_seconds = time.perf_counter() - started
    sampler = sampler_from_preset("edm", mode="equilibrium")
    state = mdtraj.Trajectory(initial_nm[None], topology)
    frames, seconds = [], []
    for seed in [20261125, 20261126]:
        before = time.perf_counter()
        state = propagate_with_embeddings(system, embedding, x0=state, lag_time_ns=1.,
                                          model=model, sampler=sampler, batch_size=1,
                                          seed=seed, progress=False)
        torch.cuda.synchronize(device)
        seconds.append(time.perf_counter() - before)
        if state.xyz.shape != (1, topology.n_atoms, 3) or not np.isfinite(state.xyz).all():
            raise ValueError("invalid propagated coordinates")
        frames.append(state.xyz[0])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw = args.out.with_suffix(".npz")
    np.savez_compressed(raw, initial_nm=initial_nm, generated_nm=np.stack(frames))
    source_dir = Path(bioemu2.__file__).resolve().parent
    report = {
        "status": "generated", "dataset": "mdCATH", "scope": "local compatibility smoke",
        "protein": name, "anchor_frame": meta["anchor_frame"], "anchor_sha256": meta["anchor_sha256"],
        "mapped_anchor_sha256": checksum(mapped), "msa_sha256": checksum(msa),
        "checkpoint_sha256": checksum(args.checkpoint), "config_sha256": checksum(args.checkpoint.with_name("config.yaml")),
        "upstream_commit": subprocess.check_output(["git", "-C", str(source_dir), "rev-parse", "HEAD"], text=True).strip(),
        "prism_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "torch": str(torch.__version__), "precision": "bf16-mixed", "device": torch.cuda.get_device_name(device),
        "sampler": "edm equilibrium", "dt_ns": 1., "n_steps": len(frames), "n_atoms": topology.n_atoms,
        "seeds": [20261125, 20261126], "init_seconds": init_seconds, "step_seconds": seconds,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "raw_output_sha256": checksum(raw), "training_overlap": "unknown", "network": "denied in Python process",
    }
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
