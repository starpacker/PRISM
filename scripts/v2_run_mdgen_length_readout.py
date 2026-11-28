"""Compare the same twelve held-out physical leads after 13- and 250-frame MDGen generations."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import traceback

import mdtraj as md
import numpy as np

from prism import data
from prism.v2 import operators
from scripts import v2_compare_mdgen_atlas as common
from scripts import v2_run_mdgen_full_cohort as full
from scripts import v2_run_mdgen_native as native
from scripts import v2_run_mdgen_training_length as pilot

ARMS = ("mdgen_13", "mdgen_250", "persistence")


@dataclass(frozen=True)
class MatchedAtoms:
    """Independent binding in original topology atom order, instead of Atom14 order."""
    source_index: np.ndarray
    residue: np.ndarray
    name: np.ndarray
    slot: np.ndarray
    mass: np.ndarray

    @classmethod
    def build(cls, topology, table):
        atoms = [a for a in topology.atoms if a.name in table[a.residue.name]]
        return cls(np.array([a.index for a in atoms]), np.array([a.residue.index for a in atoms]),
                   np.array([a.name for a in atoms]), np.array([table[a.residue.name].index(a.name) for a in atoms]),
                   np.array([a.element.mass for a in atoms]))

    def atom14(self, x):
        return np.asarray(x[:, self.residue, self.slot], dtype=float)

    def indices(self, node):
        if node["op"] != "center" or not set(node["select"]) <= {"residues", "names"}:
            raise ValueError("unexpected operand outside the registered tasks")
        mask = np.isin(self.residue, node["select"]["residues"])
        if "names" in node["select"]:
            mask &= np.isin(self.name, node["select"]["names"])
        idx = np.flatnonzero(mask)
        if not len(idx):
            raise ValueError("empty support")
        return idx


def physical_values(family, node, xyz, atoms):
    if family == "T02":
        indices = [atoms.indices(node[k]) for k in ("a", "b", "c", "d")]
        if node["op"] != "torsion" or any(len(i) != 1 for i in indices):
            raise ValueError("registered torsion must resolve to four named atoms")
        return md.compute_dihedrals(md.Trajectory(xyz, None), [[i.item() for i in indices]], periodic=False)[:, 0]
    if family == "T04":
        if node["op"] != "distance" or node["quantize"] != -1:
            raise ValueError("expected continuous residue-centroid distance")
        a, b = (xyz[:, atoms.indices(node[k])].mean(axis=1) for k in ("a", "b"))
        return np.linalg.norm(a-b, axis=1)
    if family == "T11" and node == {"op": "gyration"}:
        # Weighted second moment about the first atom, adjusted to the center of mass.
        relative = xyz - xyz[:, :1]
        w = atoms.mass / atoms.mass.sum()
        mean = np.average(relative, axis=1, weights=w)
        return np.sqrt(np.sum(relative**2 * w[None, :, None], axis=(1,2)) - np.sum(mean**2, axis=1))
    raise ValueError("unexpected registered task family")


def direct_score(family, paths, truth):
    def embed(x):
        return np.stack([np.cos(x),np.sin(x)],axis=-1) if family == "T02" else x[..., None]
    target = embed(truth.astype(float))
    samples = embed(paths.astype(float))
    def one(x):
        return float((np.linalg.norm(x - target, axis=-1).mean(axis=0)
                      - .5*np.linalg.norm(x[None] - x[:,None],axis=-1).mean(axis=(0,1))).mean())
    return {"ensemble":one(samples), "draw0":one(samples[:1])}


def load_paths(folder, expected):
    meta = common.read_json(folder/"summary.json")
    if meta["config_sha256"] != common.DIGEST(folder/"config.json"):
        raise ValueError("unbound generation summary")
    keyed = full.keyed(meta["rows"])
    if not expected <= set(keyed):
        raise ValueError("generation missing frozen paths")
    loaded = {}
    for key in sorted(expected):
        row = keyed[key]
        path = Path(row["path"])
        if common.DIGEST(path) != row["sha256"] or row["seed"] != native.seed_for(*key):
            raise ValueError("changed path, seed or resource")
        with np.load(path,allow_pickle=False) as f:
            if (f["seed"].item() != row["seed"] or not np.array_equal(f["time_ns"],np.arange(13)*4/10)
                    or f["config_sha256"].item() != row.get("generation_config_sha256",meta["config_sha256"])):
                raise ValueError("prefix metadata mismatch")
            arr = f["atom14_nm"]
            if folder != native.DEFAULT_DIR:
                full_path=Path(row["full_path"])
                if f["full_sha256"].item() != row["full_sha256"] or common.DIGEST(full_path) != row["full_sha256"]:
                    raise ValueError("changed author-length source segment")
                with np.load(full_path, allow_pickle=False) as segment:
                    full_xyz = segment["atom14_nm"]
                    if len(full_xyz)!=250 or not np.array_equal(arr, full_xyz[:13]):
                        raise ValueError("prefix differs from native full-length tensor")
            loaded[key]=arr
    return loaded


def reference_frames(replica, origin, steps):
    expected_ns = origin*.1 + np.arange(1,steps+1)*.4
    indices = np.rint(expected_ns / replica.dt_ns).astype(int)
    xyz = []
    with md.open(str(replica.path)) as reader:
        for t, index in zip(expected_ns,indices,strict=True):
            reader.seek(int(index))
            frame, time_ps, _, _ = reader.read(n_frames=1)
            if len(frame) != 1 or abs(time_ps.item()/1000-(replica.time_origin_ns+t)) > 1e-5:
                raise ValueError("reference XTC timestamp mismatch")
            xyz.append(frame[0])
    return indices, np.stack(xyz)


def readouts(stage):
    cfg, _, evaluation, table, root = common.inputs()
    phase = pilot.DEFAULT if stage == "pilot" else full.DEFAULT
    registered = common.read_json(phase/"config.json")
    expected = {(r["system"],r["origin"],r["draw"]) for r in registered["jobs"]}
    if len(expected) != (4 if stage == "pilot" else 56):
        raise ValueError("expected both independent native draws for every admitted origin")
    shorter, longer = (load_paths(folder,expected) for folder in (native.DEFAULT_DIR, phase))
    rows=[]
    with np.load(common.ANCHORS.with_suffix(".anchors.npz"),allow_pickle=False) as packed:
        for case, anchor_cfg, schedule in evaluation:
            system = case["system"]
            layout = common.verified_layout(root,case,table)
            replica = common.checked_replica(root,case)
            atoms = MatchedAtoms.build(data.atlas_topology(root / case["pdb"]), table)
            if set(layout.source) != set(atoms.source_index) or len(atoms.source_index)!=anchor_cfg["mapped_heavy_atoms"]:
                raise ValueError("independent source topology lookup disagrees on Atom14 support")
            tasks = {name:t for name,_,_,t in common.queries(case,cfg)}
            nodes = {r["task"]["id"]:r["task"]["observable"] for r in case["queries"]}
            nodes["atlas-t11-expanded-dev/0"]={"op":"gyration"}
            for i, origin in enumerate(anchor_cfg["origins"]):
                if (system,origin,0) not in expected:
                    continue
                frame_ids, xyz = reference_frames(replica,origin,cfg["steps"])
                if not np.array_equal(frame_ids,common.future_indices(origin,.1,.4,replica.dt_ns,12)):
                    raise ValueError("independent and parent future indices disagree")
                truth_structure = layout.from_source(xyz)
                anchor = packed[system][i:i+1].astype(float)/10
                streams = {"truth": [(truth_structure, xyz[:,atoms.source_index].astype(float))],
                           "persistence":[(layout.from_atom14(anchor),atoms.atom14(anchor))]}
                for name, collection in (("mdgen_13",shorter),("mdgen_250",longer)):
                    paths = [collection[system,origin,d][1:] for d in (0,1)]
                    streams[name] = [(layout.from_atom14(path),atoms.atom14(path)) for path in paths]
                for family in common.GROUPS:
                    query = schedule[origin][family]
                    task, node = tasks[query], nodes[query]
                    correct, independent = {}, {}
                    largest_error = 0.
                    for s, pair in streams.items():
                        vals,checks = [],[]
                        for structure, coords in pair:
                            registered_trace = operators.execute(task.observable,structure)
                            other = physical_values(family,node,coords,atoms).astype(float)
                            delta = registered_trace - other
                            if family=="T02":
                                delta = np.angle(np.exp(1j*delta))
                            max_delta = float(np.abs(delta).max())
                            if max_delta > (2e-5 if family=="T02" else 1e-10):
                                raise ValueError(f"independent {family} physical readout disagrees by {max_delta}")
                            largest_error=max(largest_error,max_delta)
                            vals.append(registered_trace)
                            checks.append(other)
                        correct[s], independent[s]=np.stack(vals),np.stack(checks)
                    for traces in (correct,independent):
                        traces["persistence"]=np.broadcast_to(traces["persistence"],(2,12))
                    scores = {s:common.path_scores(family,correct[s],correct["truth"][0]) for s in ARMS}
                    check_scores = {s:direct_score(family,independent[s],independent["truth"][0]) for s in ARMS}
                    discrepancy=max(abs(scores[s][k]-check_scores[s][k]) for s in ARMS for k in scores[s])
                    if discrepancy > (3e-5 if family=="T02" else 1e-10):
                        raise ValueError("independent double-sum scores disagree")
                    rows.append(dict(system=system, origin=origin, cluster=case["cluster"], query=query, family=family,
                        atom14_support=len(atoms.source_index), source_future_frames=frame_ids.tolist(),
                        task_sha256=task.hash, seeds=[native.seed_for(system,origin,d) for d in (0,1)],
                        readout_nm_or_rad={s:arr.tolist() for s,arr in correct.items()},scores=scores,
                        independent_scores=check_scores,max_readout_delta=largest_error,max_score_delta=discrepancy))
            if common.coverage._tag(replica.path) != case["xtc_stat"]:
                raise ValueError("scored ATLAS source changed")
    return rows


def aggregate(rows):
    result={}
    for family in common.GROUPS:
        subset=[r for r in rows if r["family"]==family]
        proteins={}
        for system in sorted({r["system"] for r in subset}):
            group=[r for r in subset if r["system"]==system]
            proteins[system]={k:{s:float(np.mean([r["scores"][s][k] for r in group])) for s in ARMS}
                              for k in ("ensemble","draw0")}
        macro={k:{s:float(np.mean([p[k][s] for p in proteins.values()])) for s in ARMS} for k in ("ensemble","draw0")}
        result[family]=dict(per_protein=proteins,macro=macro,independent_readout_max_delta=max(r["max_readout_delta"] for r in subset),
                            independent_score_max_delta=max(r["max_score_delta"] for r in subset))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("score","verify"))
    p.add_argument("stage",choices=("pilot","full"))
    args=p.parse_args()
    generation=pilot.DEFAULT if args.stage=="pilot" else full.DEFAULT
    out=generation/"length_readout"
    out.mkdir(exist_ok=True)
    start=time.perf_counter()
    parents={str(p):common.DIGEST(p) for p in (common.CONFIG, Path(common.__file__),Path(operators.__file__),
             generation/"config.json",generation/"summary.json",native.DEFAULT_DIR/"summary.json",
             native.DEFAULT_DIR/"config.json",full.DEFAULT/"config.json",common.ANCHORS.with_suffix(".anchors.npz"),
             common.INPUT/"atlas_multitask_protocol_v1.coverage.json",common.controls.FROZEN_CONFIG,Path(__file__))}
    try:
        rows=readouts(args.stage)
        summary=aggregate(rows)
        if len(rows)!=(6 if args.stage=="pilot" else 84):
            raise ValueError("incomplete matched readouts")
        if args.action=="score":
            common.WRITE(out/"raw.json",dict(parents=parents,rows=rows,code_commit=subprocess.check_output(
                       ["git","rev-parse","HEAD"],text=True).strip()))
            common.WRITE(out/"summary.json",dict(arms=list(ARMS),scores=summary,task_windows=len(rows),
                 origins=len(rows)//3,proteins=2,raw_sha256=common.DIGEST(out/"raw.json"),
                 elapsed_s=time.perf_counter()-start,failures=[]))
        else:
            raw,score=(common.read_json(out/name) for name in ("raw.json","summary.json"))
            if parents!=raw["parents"] or rows!=raw["rows"] or summary!=score["scores"] or score["raw_sha256"]!=common.DIGEST(out/"raw.json"):
                raise ValueError("readout replay mismatch")
            common.WRITE(out/"replay.json",dict(summary_sha256=common.DIGEST(out/"summary.json"),
                exact_canonical_scores=len(rows)*len(ARMS)*2,independent_physical_scores=len(rows)*len(ARMS)*2,
                elapsed_s=time.perf_counter()-start,failures=[]))
    except Exception:
        common.WRITE(out/f"failure_{args.action}_{time.time_ns()}.json",dict(parents=parents,traceback=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
