"""Measure how the learned peptide acquisitions change when route history is removed."""

from collections import defaultdict
import gzip
import json
import time

import numpy as np
import torch

from prism.peptide_neighborhoods import STRUCTURE_TASKS
from prism.relational_rollout import canonical_roles
from scripts import run_atom_alignment as ex
from scripts.audit_backbone_support import metrics, topology
from scripts.audit_contact_rollout_runtime import restore_bundle
from scripts.audit_peptide_information import load_protocol
from scripts.refine_atom_alignment import extras
from scripts.train_peptide_neighborhoods import RESULT, RUN


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    start = time.monotonic()
    protocol, registry, cases = load_protocol()
    rows = [r for r in cases if r[1].task in STRUCTURE_TASKS]
    clusters = {r["system"]: r["cluster"] for r in registry["validation"]}
    batch = protocol["study"]["projection_batch"]
    detailed = RESULT / "route_history.jsonl.gz"
    tables = {}
    measure = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with gzip.open(detailed, "wt") as stream:
        for seed in protocol["cfg"]["seeds"]:
            # The ranker has stopped training before either matched arm begins.
            from_arm = RUN / f"atom_{seed}.pt"
            router = restore_bundle(from_arm, "cuda:0")[0].selector
            router.use_groups = True
            for offset in range(0, len(rows), batch):
                part = rows[offset:offset + batch]
                xyz, elem, resid, role, task, _ = ex.batch(part, "cuda:0")
                role = canonical_roles(role, task)
                meta = extras(part, "cuda:0")
                history = (xyz, xyz[:, -1:].expand_as(xyz).contiguous())
                supports = [router.select_atoms(x, elem, resid, role, task,
                            meta["reference"], meta["names"], 32).cpu().numpy() for x in history]
                for row, first, last in zip(part, *supports, strict=True):
                    tr, q, origin, _ = row
                    a, b = [np.unique(index[index >= 0]) for index in (first, last)]
                    similarity = len(np.intersect1d(a, b)) / max(len(np.union1d(a, b)), 1)
                    if tr.protein not in tables:
                        tables[tr.protein] = topology(tr)
                    out = [metrics(tr, q, index, tables[tr.protein]) for index in (a, b)]
                    obs = [min(v["complete_backbone"] for v in s if v["complete_backbone"] is not None)
                           for s in out]
                    values = [similarity, *obs, len(a), len(b)]
                    measure[q.task][clusters[tr.protein]][tr.protein].append(values)
                    stream.write(json.dumps(dict(seed=seed, protein=tr.protein, task=q.task,
                        query=q.key, origin=origin, replica=tr.replica, temp=tr.temp, metrics=values),
                        allow_nan=False) + "\n")
            print(seed, "route history", round(time.monotonic()-start, 1), flush=True)
    scores = {q: np.mean([np.mean([np.mean(a, axis=0) for a in proteins.values()], axis=0)
                          for proteins in groups.values()], axis=0).tolist()
              for q, groups in measure.items()}
    ex.save(RESULT / "route_history.json", dict(scope="48-domain route-only history ablation",
        columns=["support_jaccard", "full_history_backbone", "current_only_backbone",
                 "full_history_distinct_atoms", "current_only_distinct_atoms"], rows=len(rows),
        sha256=ex.sha(detailed), scores=scores, seconds=time.monotonic()-start))


if __name__ == "__main__":
    main()
