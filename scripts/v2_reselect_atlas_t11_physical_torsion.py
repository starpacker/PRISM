"""Rescore the frozen T11 stability experiment with the corrected nonrolling selector."""

from argparse import ArgumentParser, Namespace
from collections import Counter
import gzip
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib
import traceback

import numpy as np

from scripts import v2_audit_atlas_physical_torsion as corrected
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_multitask as joint
from scripts import v2_benchmark_atlas_t11_coupling as coupling
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_refit_atlas_physical_torsion import BASE, STEMS


def rescore(warm, old):
    current = {controls._window_key(r): r for r in warm if r["family"] == "T11"}
    rescored = []
    for r in old:
        key = controls._window_key(r)
        source = current.pop(key)
        if source["trials"] != r["trials"] or source["event_lead"] != r["event_lead"]:
            raise ValueError("the T11 task or native reference changed")
        bank = np.asarray(r["candidate_scores"])
        if bank.shape != np.shape(source["candidate_scores"]):
            raise ValueError("candidate or seed inventory changed")
        seeded = {name:bank[index+1].tolist() for name,index in source["choices"].items()}
        seeded["target_history_var"] = source["seeded"]["target_history_var"]
        scores = {name:float(np.mean(value)) for name,value in seeded.items()}
        for name in ("persistence", "train_climatology", "target_history_var"):
            if source["scores"][name] != r["scores"][name]:
                raise ValueError("a T11 control unexpectedly changed")
            scores[name] = source["scores"][name]
        scores.update(warm_target=source["scores"]["target_stream"], warm_context=source["scores"]["from_T11"])
        rescored.append(dict(source, seeded=seeded, scores=scores, candidate_scores=r["candidate_scores"]))
    if current:
        raise ValueError("unscored native T11 windows")
    return rescored


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--warm", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    old_base = BASE / "atlas_multitask_context_v1"
    coupled = BASE / "atlas_t11_stable_coupling_v1"
    pure = BASE / "atlas_t11_onset_memory_v1"
    names = {name:BASE/stem for name,stem in STEMS.items()}
    cases, protocol, _, registry, _, _ = joint.load_inputs(Namespace(**names))
    started = perf_counter()
    warm, _ = corrected.checked_run(args.warm)
    previous, _ = corrected.checked_run(old_base)
    native, _ = corrected.checked_run(coupled)
    pure_rows, _ = corrected.checked_run(pure)
    checks = corrected.check_changes(previous, warm, False)
    if warm["layouts"] != previous["layouts"] or checks["changed_candidate_seed_scores"]["T11"]:
        raise ValueError("the static program bank or physical T11 warm control changed")
    current_fit, old_fit, source_fit = (json.loads(p.with_suffix(".fit.json").read_bytes())
                                        for p in (args.warm, old_base, coupled))
    gyration = {k:v for k,v in old_fit["models"].items() if k.startswith("gyration:")}
    if any(current_fit["models"][k] != v for k,v in gyration.items()) or not gyration:
        raise ValueError("frozen T11 warm model differs from fresh corrected fit")
    pure_map = {controls._window_key(r):r["scores"] for r in pure_rows}
    paths = {name:args.out.with_suffix(ext) for name,ext in (("config",".config.json"), ("fit",".fit.json"),
        ("raw",".raw.json.gz"), ("replay",".replay.json"), ("summary",".summary.json"), ("failure",".failure.json"))}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError(args.out)
    deps = [p.with_suffix(ext) for p in (args.warm, old_base, coupled, pure) for ext in (".summary.json", ".fit.json")]
    deps.append(args.warm.with_suffix(".lineage.json"))
    coverage._write(paths["config"], dict(correction="R1-fitted corrected nonrolling shared ranker; frozen T11 kernels and candidate paths",
        parents={str(p):coverage._digest(p) for p in deps}, models_refitted=False, training_seconds=0,
        source_sha256={str(p):coverage._digest(p) for p in (Path(__file__), Path("scripts/v2_benchmark_atlas_t11_coupling.py"),
            Path("scripts/v2_benchmark_atlas_multitask.py"), Path("prism/v2/operators.py"))},
        code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        validated_warm_candidate_scores=checks["candidate_seed_scores"]["T11"], seeds=protocol["seeds"],
        samples_per_seed=protocol["rollout_samples"], statistic=protocol["metric"], variants=coupling.VARIANTS))
    digest = coverage._digest(paths["config"])
    try:
        variants = {}
        for name in coupling.VARIANTS:
            archive = source_fit["variants"][name]
            models = dict(current_fit["models"])
            models.update({k:archive["models"][k] for k in gyration})
            variants[name] = dict(models=models, audit=archive["audit"])
        fit = dict(config_sha256=digest, variants=variants, rankers=current_fit["rankers"], var=current_fit["var"])
        coverage._write(paths["fit"], fit)
        layouts = {controls._case_key(r["record"]):r for r in warm["layouts"]}
        local = [r for r in warm["rows"] if r["family"] != "T11"]
        restored = json.loads(paths["fit"].read_bytes())
        root = Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
        rows, results, stats = {}, {}, {}
        for name in coupling.VARIANTS:
            rows[name] = rescore(warm["rows"], native[name])
            counts = Counter(row["track"] for row in rows[name])
            if {t:v["common_origins"] for t,v in registry.items() if t != "train"} != counts:
                raise ValueError("missing or duplicated T11 development task windows")
            results[name] = joint.replay(root, cases, local + rows[name], layouts, dict(restored, **restored["variants"][name]), protocol)
            stats[name] = coupling.report(rows[name], pure={key:{"full_scalar":v[name]} for key,v in pure_map.items()})
        fit_sha = coverage._digest(paths["fit"])
        coverage._write(paths["replay"], dict(config_sha256=digest, fit_sha256=fit_sha, failures=[], results=results))
        with paths["raw"].open("xb") as stream, gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as packed:
            packed.write(json.dumps(rows, separators=(",",":"), allow_nan=False).encode())
        coverage._write(paths["summary"], dict(config_sha256=digest, fit_sha256=fit_sha, failures=[],
            replay_sha256=coverage._digest(paths["replay"]), raw_sha256=coverage._digest(paths["raw"]),
            elapsed_s=perf_counter()-started, variants=stats))
        print("rescored", counts)
    except Exception:
        coverage._write(paths["failure"], dict(config_sha256=digest, elapsed_s=perf_counter()-started,
                                               error=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
