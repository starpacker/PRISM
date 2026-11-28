"""Replay the frozen ATLAS T03 development benchmark through the reusable circular TaskSpec."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib

import joblib
import numpy as np

from prism.v2 import dynamics
from prism.v2.benchmark import benchmark_case
from prism.v2.benchmark_scores import circular_passage_cdf, score_passage_cdf
from prism.v2.labels import circular_initial_core
from prism.v2.taskspec import parse_task
from scripts import v2_audit_atlas_rotamer_native as native
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_rotamer as baseline
from scripts.v2_benchmark_task_coverage import _write

SOURCE = Path("results/benchmark/atlas_t03_rotamer_v1")
DEFAULT_OUT = Path("results/benchmark/atlas_t03_taskspec_v1")
LEGACY = {
    "scripts/v2_benchmark_atlas_rotamer.py": "75b3de12555426e638199920fe0ab2ae3277bed440478069f287b979c9271e8b",
    "scripts/v2_audit_atlas_rotamer_native.py": "d935ee418e6d53d13733f4e2628508d99ae9d7ac10162fdacf2604be96873da4",
    str(SOURCE/"config.json"): "d19def0b017c9719ddeabf902998a96dedd34af69b01490b5cb7b64e70522947",
    str(SOURCE/"summary.json"): "389954673e5de9b9beae4b6b99a25085b164f2ae1134dd09a2d4004ada65f7d9",
    str(SOURCE/"native_independent_audit.json"): "020dbd4d1cf755fd13bad041182c0fb35b45ea02421c8e064901316ef001af56",
}
CODE = tuple(Path(p) for p in ("prism/v2/taskspec.py","prism/v2/labels.py","prism/v2/benchmark.py",
    "prism/v2/benchmark_scores.py","prism/v2/operators.py","prism/v2/dynamics.py","scripts/v2_benchmark_atlas_controls.py",
    "scripts/v2_replay_t03_taskspec.py"))
ROLES = {"validation_protein", "validation_replica", "validation_replica_3"}
IDENTITY = ("track","cluster","system","replica","query","origin")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def json_file(path):
    return json.loads(path.read_bytes())


def rows_file(path):
    with gzip.open(path, "rt") as handle:
        return json.load(handle)


def key(row):
    return tuple(row[k] for k in IDENTITY)


def dsl(q):
    return dict(id=q["id"], observable=q["observable"], prediction=dict(type="circular_first_passage",
        unit="rad", horizon_ns=5., dwell_ns=.2, circular_cores=dict(centers_rad=np.deg2rad([-60.,60.,180.]).tolist(),
            half_width_rad=float(np.pi/4), initial_dwell_frames=2)), protocol=dict(stride_ns=.1,observed_history_ns=2.),
        budget=dict(max_dim=1,max_history_ns=2.,max_program_nodes=16))


def register():
    source_files = LEGACY | {str(SOURCE/k):v for k,v in json_file(SOURCE/"summary.json")["source_hashes"].items()}
    if any(digest(Path(p))!=h for p,h in source_files.items()):
        raise ValueError("frozen reference changed")
    cases = json_file(SOURCE/"config.json")["cases"]
    sites = []
    for case in cases:
        if case["track"] == "train":
            continue
        if case["track"] not in ROLES:
            raise ValueError("only frozen development tracks are admissible")
        for q in case["queries"]:
            program = dsl(q)
            task = parse_task(program)
            sites.append(dict(track=case["track"],cluster=case["cluster"],system=case["system"],replica=case["replica"],
                              query=q["id"],atom_indices=q["atom_indices"],dsl=program,task_sha256=task.hash))
    if len(sites)!=222:
        raise ValueError("uncovered development sites")
    return dict(schema="prism-atlas-T03-circular-TaskSpec-replay-v1",source_sha256=source_files,
                code_sha256={str(p):digest(p) for p in CODE},source_commit=subprocess.check_output(
                    ["git","rev-parse","HEAD"],text=True).strip(),seeds=list(baseline.SEEDS),draws=32,sites=sites,
                protocol=dict(registered=3108,eligible=2961,events=1033,arms=list(baseline.ARMS),
                    fitting="restore all frozen R1 model parameters; none fitted in migration",
                    generation="Use only 21 archived real prefix angles and static DSL. All forecasts sealed before reference pass.",
                    reference="Read 111 native XTCs in the second pass. Compare projected-bond angles and independent scalar degree-interval first entry.",
                    scores="original 49-lead mean and terminal CDF Brier, three seeds averaged where applicable"))


def worker_init():
    global VAR, KERNELS, CLIMATE, DIRECT
    state = json_file(SOURCE/"fit.json")
    VAR, KERNELS = baseline.restore(state)
    CLIMATE = state["climatology"]
    DIRECT = joblib.load(SOURCE/"direct.joblib")


def forecast_shard(arguments):
    sites, records = arguments
    tasks = {s["query"]:parse_task(s["dsl"]) for s in sites}
    pieces = []
    for row in records:
        task = tasks[row["query"]]
        prefix = np.asarray(row["prefix"])
        initial = circular_initial_core(task, prefix)
        if initial != row["initial_basin"]:
            raise ValueError("DSL eligibility differs from frozen forecast")
        output = dict(zip(IDENTITY,key(row),strict=True), initial_core=initial,task_sha256=task.hash)
        if initial is not None:
            identity = [row[k] for k in ("system","replica","origin","query")]
            subseed = int.from_bytes(sha256(json.dumps(identity).encode()).digest()[:4],"little")
            lags = task.horizon_frames-task.dwell_frames+1
            features = baseline.time_features(baseline.features(prefix[None]))
            curves = dict(persistence=[circular_passage_cdf(task,prefix,np.full((1,task.horizon_frames),prefix[-1]))],
                          climatology=[CLIMATE[str(initial)]],direct_hgb=[np.maximum.accumulate(DIRECT.predict_proba(features)[:,1])])
            path_hashes = {}
            for seed in baseline.SEEDS:
                rng = np.random.default_rng(np.random.SeedSequence([seed,subseed]))
                innovations = rng.normal(size=(1,32,task.horizon_frames,2))
                angle_path = controls.decode("T02",dynamics.generate_batch(VAR,controls.encode("T02",prefix)[None],innovations)[0])
                uniforms = rng.uniform(size=(32,task.horizon_frames,2))
                paths = {"var21":angle_path} | {arm:baseline.angular_paths(prefix,kernel,uniforms) for arm,kernel in KERNELS.items()}
                for arm, angles in paths.items():
                    curves.setdefault(arm,[]).append(circular_passage_cdf(task,prefix,angles))
                    path_hashes.setdefault(arm,[]).append(sha256(np.asarray(angles,dtype="<f8").tobytes()).hexdigest())
            for arm, cdf in curves.items():
                if len(cdf[0])!=lags or not np.array_equal(cdf,row["cdf"][arm]):
                    raise ValueError(f"seeded {arm} CDF differs at {identity}")
            if set(curves)!=set(row["cdf"]):
                raise ValueError("unscored frozen method")
            output["cdf"] = {arm:np.asarray(cdf).tolist() for arm,cdf in curves.items()}
            output["generated_rad_sha256"] = path_hashes
        elif "cdf" in row:
            raise ValueError("legacy predicted an ineligible origin")
        pieces.append(output)
    return pieces


def forecast(dest, cfg, workers):
    start = perf_counter()
    source = rows_file(SOURCE/"forecast.json.gz")
    by_source, sites = defaultdict(list), defaultdict(list)
    for group, rows in ((by_source,source["rows"]),(sites,cfg["sites"])):
        for row in rows:
            group[(row["track"],row["system"],row["replica"])].append(row)
    if by_source.keys()!=sites.keys() or len(sites)!=111:
        raise ValueError("forecast and DSL membership differ")
    with ProcessPoolExecutor(max_workers=workers,initializer=worker_init) as pool:
        output = [row for shard in pool.map(forecast_shard,((sites[k],v) for k,v in by_source.items())) for row in shard]
    if len(output)!=3108 or len({key(r) for r in output})!=3108:
        raise ValueError("duplicate or missing forecast")
    baseline.packed_write(dest/"forecasts.json.gz",dict(rows=output,config_sha256=digest(dest/"config.json"),
        workers=workers,training_s=0,forecast_replay_s=perf_counter()-start,failures=[]))


def compare_summary(actual, reference):
    if isinstance(actual, dict):
        if actual.keys()!=reference.keys():
            raise ValueError("summary comparison keys differ")
        return max((compare_summary(v,reference[k]) for k,v in actual.items()),default=0.)
    return float(np.abs(np.asarray(actual,dtype=float)-reference).max())


def evaluate(dest, cfg, workers):
    start = perf_counter()
    archive = rows_file(dest/"forecasts.json.gz")
    if archive["config_sha256"]!=digest(dest/"config.json"):
        raise ValueError("mismatched forecast registration")
    predicted = {key(r):r for r in archive["rows"]}
    old = {key(r):r for r in rows_file(SOURCE/"raw.json.gz")["rows"]}
    tasks = {tuple(s[k] for k in IDENTITY[:-1]):parse_task(s["dsl"]) for s in cfg["sites"]}
    cases = [c for c in json_file(SOURCE/"config.json")["cases"] if c["track"] in ROLES]
    atlas_root = Path(tomllib.loads(Path("configs/local.toml").read_text())["paths"]["atlas"])
    scored, counts = [], Counter()
    max_error = 0.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for windows, evidence in pool.map(native.reference_case,((atlas_root,c) for c in cases)):
            counts["native_angles"] += evidence["native_angles"]
            counts["partial_prefix_tails"] += evidence["incomplete_prefix"]
            counts["partial_future_tails"] += evidence["complete_prefix_incomplete_future"]
            for identity, initial, prefix, future, independent_onset in windows:
                row = predicted.pop(identity)
                task = tasks[identity[:-1]]
                case = benchmark_case(task,np.r_[prefix,future],len(prefix)-1)
                if (row["initial_core"]!=initial or (case is None)!=(initial is None) or row["task_sha256"]!=task.hash):
                    raise ValueError("native and DSL eligibility disagree")
                if case is None:
                    if "cdf" in row or identity in old:
                        raise ValueError("ineligible predicted or scored window")
                    continue
                reference = old.pop(identity)
                onset = case.label.event_frame-case.label.start if case.label.event else None
                if onset!=reference["event_lead"] or onset!=independent_onset:
                    raise ValueError("DSL and independent native reference onset differ")
                counts["seeded_ensembles"] += sum(map(len,row["generated_rad_sha256"].values()))
                scores = {}
                for arm, cdfs in row["cdf"].items():
                    counts["probabilities"] += np.size(cdfs)
                    vals = {}
                    for mode, survival in (("onset_brier",True),("terminal_brier",False)):
                        value = np.mean([score_passage_cdf(task,curve,case.label,survival=survival) for curve in cdfs])
                        vals[mode] = float(value)
                        max_error = max(max_error,abs(value-reference["scores"][arm][mode]))
                        counts["window_metrics"] += 1
                    scores[arm] = vals
                scored.append(dict(zip(IDENTITY,identity,strict=True),event_lead=onset,scores=scores))
    summary = baseline.summarize(archive["rows"],scored)
    summary_error = compare_summary(summary,json_file(SOURCE/"summary.json")["coverage"])
    if (predicted or old or len(scored)!=2961 or sum(r["event_lead"] is not None for r in scored)!=1033
            or max(max_error,summary_error)>1e-15):
        raise ValueError("native labels or scores fail frozen acceptance")
    baseline.packed_write(dest/"scores.json.gz",dict(rows=scored,forecasts_sha256=digest(dest/"forecasts.json.gz")))
    _write(dest/"summary.json",dict(schema=cfg["schema"],tracks=summary,counters=dict(counts),
        source_archives=cfg["source_sha256"],source_commit=cfg["source_commit"],code_sha256=cfg["code_sha256"],
        input_output_sha256={k:digest(dest/k) for k in ("config.json","forecasts.json.gz","scores.json.gz")},
        exact_probabilities=counts["probabilities"],max_abs_window_brier=max_error,max_abs_summary=summary_error,
        generated_angular_paths=cfg["draws"]*counts["seeded_ensembles"],costs=dict(training_s=0,workers=workers,
            forecast_replay_s=archive["forecast_replay_s"],reference_and_scores_s=perf_counter()-start),failures=[]))


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("register","forecast","evaluate"))
    ap.add_argument("--out",type=Path,default=DEFAULT_OUT)
    ap.add_argument("--workers",type=int,choices=range(1,5),default=4)
    args = ap.parse_args()
    out = args.out
    if args.stage == "register":
        _write(out/"config.json",register())
        return
    cfg = json_file(out/"config.json")
    if any(digest(Path(p))!=v for refs in (cfg["code_sha256"],cfg["source_sha256"]) for p,v in refs.items()):
        raise ValueError("changed source or implementation")
    if args.stage == "forecast":
        forecast(out,cfg,args.workers)
    else:
        evaluate(out,cfg,args.workers)


if __name__ == "__main__":
    main()
