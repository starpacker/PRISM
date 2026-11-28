"""Apply the fitted single-frame PRISM controls to the newly frozen Atom14 inputs."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from scripts import v2_compare_mdgen_atlas as paired
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_replay_atlas_context import restore_ranker


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    cfg, _, _, table, root = paired.inputs()
    extended = paired.INPUT / "atlas_external_expansion_v1"
    frozen = paired.read_json(extended/"config.json")
    summary = paired.read_json(extended/"summary.json")
    if summary["failures"] or summary["static_failures"]:
        raise ValueError("native extension contains source failures")
    for name, digest in summary["source_receipts"].items():
        if paired.DIGEST(extended/name) != digest:
            raise ValueError("changed registered native inputs")
    parent = paired.INPUT / "atlas_native_comparison_v2"
    state = paired.read_json(parent/"fit.json")
    previous = paired.read_json(parent/"forecast.json")
    if previous["fit_sha256"]!=paired.DIGEST(parent/"fit.json") or state["config_sha256"]!=paired.DIGEST(paired.CONFIG):
        raise ValueError("single-frame training weights or protocol changed")
    ranker = restore_ranker(paired.read_json(paired.ROOT/cfg["ranker_checkpoint"])["rankers"]["static"])
    models = paired.restore(state)
    registry = {row["system"]:row for row in paired.read_json(extended/"raw.json")["rows"]}
    preds = []
    start = time.perf_counter()
    with np.load(extended/"anchors.npz",allow_pickle=False) as arrays:
        for case in frozen["cases"]:
            system = case["system"]
            entry = registry[system]
            if not entry["common_origins"]:
                continue
            values = arrays[system]
            if sha256(values.tobytes()).hexdigest()!=entry["anchor"]["anchor_sha256"]:
                raise ValueError("changed native input tensor")
            layout = paired.verified_layout(root,case,table)
            tasks = {original:(family,group,task) for original,family,group,task in paired.queries(case,cfg)}
            common = [w for w in entry["t11"]["risk"] if w["tasks"]]
            if [w["origin"] for w in common] != entry["common_origins"] or len(values)!=len(common):
                raise ValueError("extension does not preserve matched origins")
            for i,window in enumerate(common):
                origin = window["origin"]
                anchor = layout.from_atom14(values[i:i+1].astype(float)/10)
                seeds = [paired.draw_seed(cfg,system,origin,draw) for draw in cfg["draws"]]
                for family in paired.GROUPS:
                    name = window["tasks"][family]
                    actual, group, task = tasks[name]
                    if actual!=family:
                        raise ValueError("extended query family differs from registration")
                    result = paired.forecast_one(cfg,models,ranker,anchor,task,family,group,seeds)
                    preds.append(dict(system=system,origin=origin,query=name,family=family,seeds=seeds,**result))
    if len(preds)!=len(paired.GROUPS)*summary["packed_origins"]:
        raise ValueError("incomplete predictions")
    coverage._write(args.out,dict(rows=preds,failures=[],fit_sha256=paired.DIGEST(parent/"fit.json"),
                   extension_sha256=paired.DIGEST(extended/"summary.json"),ranker_sha256=cfg["parents"][cfg["ranker_checkpoint"]],
                   code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                   code_sha256=coverage._digest(Path(__file__)), comparator_sha256=coverage._digest(Path(paired.__file__)),
                   elapsed_s=time.perf_counter()-start, external_native_rollout="pending"))
    print(args.out,len(preds),coverage._digest(args.out),flush=True)


if __name__=="__main__":
    main()
