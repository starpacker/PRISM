"""Apply a fitted PRISM checkpoint to a PDB and JSON task specification."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import mdtraj as md
import numpy as np
import torch

from prism.learned_data import describe_all, geometry_pool
from prism.learned_geometry import Geometry, Task, resolve_atoms
from prism.splits import stable_rank
from scripts.evaluate_learned_projector import load_fitted
from scripts.train_learned_projector import protocol


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("pdb", type=Path, help="reference topology, in the same atom order as optional XTC")
    parser.add_argument("task", type=Path, help="JSON task with chain:resSeq:atom or zero-based atom indices")
    parser.add_argument("--history-xtc", type=Path, help="optional initial trajectory; reads only the allowed history")
    args = parser.parse_args()
    registry, _, _, digest = protocol()
    fit, models = load_fitted(args.checkpoint, digest)
    model, cfg = models["projector"], fit["config"]
    structure = md.load_pdb(str(args.pdb))
    reference = structure.xyz[0]
    requested = json.loads(args.task.read_bytes())
    task = Task.parse(resolve_atoms(requested, structure.topology), len(reference))
    pool = []
    limit = cfg["channels"]
    counts = (limit//3, limit//3, limit//6, limit-2*(limit//3)-limit//6)
    registered = registry["systems"].get(args.pdb.stem)
    if registered and sha256(args.pdb.read_bytes()).hexdigest() == registered["pdb_sha256"]:
        pool = [Geometry(item["op"], tuple(item["atoms"])) for item in registered["channels"]]
    else:
        seed = int(stable_rank(cfg["seed"], args.pdb.stem)[:16], 16)
        random = np.random.default_rng(seed)
        for group, count in zip(geometry_pool(structure), counts, strict=True):
            pool.extend(group[i] for i in random.permutation(len(group))[:count])
    if len(pool) < cfg["slots"]:
        raise ValueError("structure supplies fewer supported coordinates than the trained budget")
    atom_residues = np.array([a.residue.index for a in structure.topology.atoms])
    traits = torch.tensor([describe_all(pool, task.geometry, reference, atom_residues, task.steps)], dtype=torch.float32)
    selected = model.projector.select(traits)[1][0].tolist()
    result = {"task": task.to_dict(), "selected": [
        {"op": pool[i].op, "indices": list(pool[i].atoms),
         "atoms": [str(structure.topology.atom(k)) for k in pool[i].atoms]} for i in selected]}
    if args.history_xtc:
        with md.open(str(args.history_xtc)) as reader:
            frames, times, _, _ = reader.read(n_frames=cfg["history"], stride=cfg["stride"])
        if len(frames) != cfg["history"] or frames.shape[1:] != reference.shape:
            raise ValueError("history has too few frames or its atom count differs")
        if not np.allclose(np.diff(times) / 1000, 0.1, rtol=0, atol=1e-5):
            raise ValueError("history does not match the fitted 0.1 ns time step")
        values = np.stack([s.normalized(frames, reference) for s in pool], axis=1)
        features = torch.as_tensor(values[None], dtype=traits.dtype)
        history, context, readout, _ = model.encode(traits, features)
        draws = cfg["evaluation_draws"]
        rng = torch.Generator().manual_seed(fit["seed"])
        noise = torch.randn((draws, task.steps, cfg["slots"], 2), generator=rng)
        generated, _ = model.dynamics.rollout(history.expand(draws, -1, -1, -1),
                                               context.expand(draws, -1, -1), task.steps, noise)
        prediction = model.decode(generated, readout.expand(draws, -1, -1)).numpy()
        origin = task.geometry.evaluate(reference)
        if task.geometry.op == "torsion":
            relative = np.arctan2(prediction[..., 1], prediction[..., 0]+1)
            absolute = relative + np.arctan2(origin[1], origin[0])
            values = (np.degrees(absolute)+180) % 360-180
            unit = "degree"
        else:
            scale = 3 if task.geometry.op == "contact_fraction" else 10
            values = prediction[..., 0]/scale + origin[0]
            unit = "fraction" if task.geometry.op == "contact_fraction" else "nm"
        result.update(values=values.tolist(), unit=unit, dt_ns=0.1)
        if task.threshold is not None:
            result["first_sustained_event_frame"] = task.event(values).tolist()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
