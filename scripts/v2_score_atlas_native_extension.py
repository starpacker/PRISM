"""Score every available native-length path in the prospective cohort and preserve uncovered denominators."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import numpy as np

from prism import data
from prism.v2.operators import execute
from scripts import v2_compare_mdgen_atlas as paired


BASE = paired.INPUT
EXT = BASE / "atlas_external_expansion_v1"
NATIVE = BASE / "mdgen_native_atlas_external_v1"


def key(row):
    return row["system"],row["origin"],row["draw"]


def group_means(rows, arms):
    result = {}
    for family in paired.GROUPS:
        by_protein = defaultdict(list)
        for row in rows:
            if row["family"]==family:
                by_protein[row["system"]].append(row)
        macro = {}
        proteins = {}
        for metric in ("ensemble","draw0"):
            per = {s:{arm:float(np.mean([r["scores"][arm][metric] for r in values])) for arm in arms}
                   for s,values in sorted(by_protein.items())}
            proteins[metric] = per
            macro[metric] = {arm:float(np.mean([p[arm] for p in per.values()])) for arm in arms} if per else {}
        result[family] = dict(origins={s:len(v) for s,v in by_protein.items()}, per_protein=proteins, macro=macro)
    return result


def native_draws(cfg, registry, result, manifest):
    if result["config_sha256"]!=paired.DIGEST(NATIVE/"config.json"):
        raise ValueError("native generation summary does not bind its configuration")
    expected = {(r["system"],o,d) for r in registry.values() for o in r["common_origins"] for d in cfg["draws"]}
    planned = {key(r):r for r in manifest["jobs"]}
    recorded = [key(r) for k in ("rows","failed","not_run") for r in result[k]]
    if set(planned)!=expected or set(recorded)!=expected or len(recorded)!=len(expected):
        raise ValueError("native success, failure and unrun lists do not partition the registered draws")
    draws = {}
    for row in result["rows"]:
        system,origin,draw = key(row)
        path = paired.ROOT/row["path"]
        seed = paired.draw_seed(cfg,system,origin,draw)
        if (row["seed"]!=seed or planned[key(row)]["path"]!=row["path"] or path.parent!=NATIVE
                or paired.DIGEST(path)!=row["sha256"]):
            raise ValueError("native external path or seed differs from the protocol")
        with np.load(path,allow_pickle=False) as ar:
            xyz = ar["atom14_nm"]
            if (int(ar["seed"])!=seed or not np.allclose(ar["time_ns"],np.arange(13)*.4,atol=1e-8,rtol=0)
                    or xyz.shape[0]!=13 or int(ar["full_shape"][0])!=250 or not np.isfinite(xyz).all()):
                raise ValueError("native external trajectory violates model length or relative time")
            draws[key(row)] = xyz
    return draws


def evaluate():
    cfg, _, _, table, root = paired.inputs()
    static = paired.read_json(EXT/"config.json")
    reg = {r["system"]:r for r in paired.read_json(EXT/"raw.json")["rows"]}
    external = paired.read_json(NATIVE/"summary.json")
    manifest = paired.read_json(NATIVE/"config.json")
    predictions = paired.read_json(EXT/"forecast.json")
    prior = paired.read_json(BASE/"atlas_native_comparison_v2"/"summary.json")
    if predictions["fit_sha256"]!=paired.DIGEST(BASE/"atlas_native_comparison_v2"/"fit.json"):
        raise ValueError("prospective control weights differ")
    if predictions["extension_sha256"]!=paired.DIGEST(EXT/"summary.json") or predictions["failures"] or prior["failures"]:
        raise ValueError("reference or forecast registration changed")
    draws = native_draws(cfg,reg,external,manifest)
    indexed = {(r["system"],r["origin"],r["family"]):r for r in predictions["rows"]}
    rows = []
    for case in static["cases"]:
        system = case["system"]
        current = reg[system]
        if not current["common_origins"]:
            continue
        replica = paired.checked_replica(root,case)
        layout = paired.verified_layout(root,case,table)
        tasks = {name:task for name,_,_,task in paired.queries(case,cfg)}
        for window in current["t11"]["risk"]:
            if not window["tasks"]:
                continue
            origin = window["origin"]
            frames = paired.future_indices(origin,.1,.4,replica.dt_ns,12)
            reference = layout.from_source(data.read_sample(replica,frames).xyz_nm)
            available = [d for d in cfg["draws"] if (system,origin,d) in draws]
            native = [layout.from_atom14(draws[system,origin,d]) for d in available]
            for family,name in window["tasks"].items():
                rec = indexed.pop((system,origin,family))
                task = tasks[name]
                if rec["query"]!=name or rec["task_sha256"]!=task.hash:
                    raise ValueError("physical native task differs from saved PRISM forecast")
                truth = execute(task.observable,reference)
                all_draws = [execute(task.observable,trajectory) for trajectory in native]
                errors = []
                if family=="T02":
                    errors.append(paired.compare_native_dihedrals(task,reference,truth))
                    errors.extend(paired.compare_native_dihedrals(task,traj,vals) for traj,vals in zip(native,all_draws,strict=True))
                scores = {a:paired.path_scores(family,v,truth) for a,v in rec["forecasts"].items()}
                if available==cfg["draws"]:
                    scores["mdgen_250"]=paired.path_scores(family,np.stack(all_draws)[:,1:],truth)
                rows.append(dict(system=system,cluster=case["cluster"],origin=origin,query=name,family=family,
                                 reference_indices=frames.tolist(),truth=truth.tolist(),native_draws=available,
                                 native_readouts=[values.tolist() for values in all_draws],scores=scores,
                                 independent_dihedral_max_abs_rad=errors))
    if indexed or len(rows)!=len(predictions["rows"]):
        raise ValueError("unmatched PRISM window identities")
    return rows,external


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("score","verify"))
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    dest=args.out
    start=time.perf_counter()
    rows,external=evaluate()
    native_rows=[r for r in rows if "mdgen_250" in r["scores"]]
    diagnostics=Counter(r["system"] for r in native_rows if r["family"]=="T02")
    arms=("persistence","target_only","fixed_auxiliary","static_projector")
    parents={str(f.relative_to(paired.ROOT)):paired.DIGEST(f) for f in
             (EXT/"config.json",EXT/"summary.json",EXT/"forecast.json",NATIVE/"config.json",NATIVE/"summary.json",paired.CONFIG)}
    summary=dict(parents=parents,requested_draws=external["requested_paths"],generated=external["path_count"],
                 failed=len(external["failed"]),not_run=len(external["not_run"]),all_windows=len(rows),
                 all_prism=group_means(rows,arms),matched_windows=len(native_rows),
                 matched_proteins=dict(diagnostics),matched=group_means(native_rows,(*arms,"mdgen_250")))
    if args.stage=="score":
        dest.mkdir(exist_ok=False,parents=True)
        paired.WRITE(dest/"raw.json",dict(rows=rows,parents=parents))
        paired.WRITE(dest/"summary.json",summary | dict(raw_sha256=paired.DIGEST(dest/"raw.json"),
                                                       score_s=time.perf_counter()-start))
    else:
        archived=paired.read_json(dest/"summary.json")
        if (archived["raw_sha256"]!=paired.DIGEST(dest/"raw.json") or
                paired.read_json(dest/"raw.json")!=dict(rows=rows,parents=parents)
                or any(archived[k]!=v for k,v in summary.items())):
            raise ValueError("prospective source replay differs")
        paired.WRITE(dest/"replay.json",dict(replayed_windows=len(rows),matched_windows=len(native_rows),
                     summary_sha256=paired.DIGEST(dest/"summary.json"),elapsed_s=time.perf_counter()-start))
    print(args.stage,dest,len(rows),len(native_rows),flush=True)


if __name__=="__main__":
    main()
