"""Frozen 16 ns source-shift development test of ATLAS neural physical-distance dynamics."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import traceback

import numpy as np
import torch

from prism.v2.benchmark_scores import _mean_crps
from prism.v2.neural_memory import generate_physical
from scripts import v2_benchmark_fastfolding_transfer as previous
from scripts import v2_train_atlas_neural_memory as trainer
from scripts.v2_benchmark_task_coverage import _write
from scripts.v2_replay_t03_taskspec import digest, json_file, rows_file

BASE = Path("results/benchmark")
FER = BASE/"fastfolding_t01_expanded_v1/fastfolding_t01_linked_native_v1.json"
OLD = BASE/"fastfolding_t01_atlas_volatility_v1"
DEST = BASE/"fastfolding_neural_distance_v1"
MODEL = BASE/"atlas_neural_memory_v1"
SEEDS = (20261128,20261129,20261130)
TRAIN = (20261231,20270101,20270102)
BRIDGE_SALT = 8242


def hold_prefix(x):
    x = np.asarray(x,dtype=float)
    if x.ndim!=2 or x.shape[1]!=11 or not np.isfinite(x).all() or np.any(x<=0):
        raise ValueError("exactly eleven positive distance observations are required")
    return np.repeat(x,2,axis=1)[:,:21]


def read_native_leads(generated):
    generated = np.asarray(generated)
    if generated.ndim!=3 or generated.shape[-1]!=160:
        raise ValueError("160 fine generated frames are required")
    return generated[...,1::2]


def fine_innovations(keys, seed):
    values = []
    for case,target in keys:
        code = int.from_bytes(sha256(f"{case}:{target}".encode()).digest()[:4],"little")
        coarse = np.random.default_rng([seed,code]).standard_normal((32,80,1))
        bridge = np.random.default_rng([seed,code,BRIDGE_SALT]).standard_normal(coarse.shape)
        fine = np.empty((32,160,1))
        fine[:,::2] = (coarse+bridge)/np.sqrt(2.)
        fine[:,1::2] = (coarse-bridge)/np.sqrt(2.)
        values.append(fine)
    return np.array(values)


def register(model):
    old = json_file(OLD.with_suffix(".config.json"))
    geo = json_file(FER)
    neural = json_file(model/"config.json")
    fields = ("system","cluster","replica","seq_hash","pdb_sha256")
    source = lambda record: tuple(record[k] for k in fields)
    if (len(old["training"])!=30 or set(map(source,old["training"]))!=set(map(source,neural["training"]))
            or old["static_sequence_screen"]["excluded"] or tuple(neural["train_seeds"])!=TRAIN
            or tuple(old["seeds"])!=SEEDS or old["stride_ns"]!=.2 or old["forecast_frames"]!=80
            or old["samples_per_seed"]!=32 or geo["prefix"]!=old["prefixes"] or geo["truth"]!=old["evaluator"]):
        raise ValueError("neural training and independently screened transfer identities or clock changed")
    source_hashes = {str(p):digest(p) for p in (FER,model/"config.json",OLD.with_suffix(".config.json"),
        OLD.with_suffix(".fit.json"),OLD.with_suffix(".summary.json"),OLD.with_suffix(".raw.json.gz"),
        Path("prism/v2/neural_memory.py"),Path(trainer.__file__),Path(previous.__file__),Path(__file__))}
    valid = [r for r in geo["windows"] if not r["failures"]]
    if len(valid)!=42 or len({r["case_id"] for r in valid})!=42:
        raise ValueError("FastFolding denominator changed")
    return dict(schema="prism-FastFolding-neural-distance-transfer-v1",commit=subprocess.check_output(
        ["git","rev-parse","HEAD"],text=True).strip(),files=source_hashes,prefix=geo["prefix"],evaluator=geo["truth"],
        parent_distance_baseline=str(OLD),training=str(model),training_seeds=TRAIN,innovation_seeds=SEEDS,
        zero_shot_arms=list(trainer.ARMS)+["frozen_linear"],primary_arm="four_multi",
        primary="time-mean empirical CRPS in nm over leads 0.2..16 ns, independently scored per 32 paths/innovation seed/fit, "
                "then mean over seeds, instances within source, sources within protein and the three proteins equally",
        state="target-only scalar, two persistent scalars for EMA and one for four_markov",
        input="11 real FastFolding distance frames at 0.2 ns covering -2..0 ns; repeat each previous real frame once at an odd "
              "0.1 ns grid position excluding a repeat after the final observation; independent 160 internal steps; read 2,4,...,160",
        innovation_bridge=dict(salt=BRIDGE_SALT,transform="fine pair (z+b,z-b)/sqrt(2); z is the archived transfer "
                "baseline's coarse innovation and b is independent using the frozen salt"),
        physical_type="T04",physical_scale=1.,normalization=neural["normalizations"]["T04"],
        source_shift="ATLAS T04 is distance between residue atom centroids at selected contact pairs; FastFolding T01 uses "
            "two static sequence-fraction Ca atom pairs. Physical units are nm. T04 is a model distance type, T01 the evaluated task.",
        fractions=old["target_fractions"],declared_windows=len(geo["windows"]),registered=[{k:r[k] for k in (
            "case_id","origin_time_ps","protein_group","run_directory_name")} for r in valid],
        simulation_role="three protein groups, four clock-linked sources; descriptive source-shift only; no target fit, tuning or calibration",
        external_sequence_screen=old["static_sequence_screen"])


def setup(dest):
    cfg = json_file(dest/"config.json")
    for p,h in cfg["files"].items():
        if digest(Path(p))!=h:
            raise ValueError(f"frozen source changed: {p}")
    prefix = cfg["prefix"]
    if digest(Path(prefix["path"]))!=prefix["sha256"]:
        raise ValueError("archived prefix changed")
    doc = json_file(Path(prefix["path"]))
    if doc["unit"]!="nm" or doc["relative_times_ps"]!=list(range(-2000,1,200)):
        raise ValueError("invalid FastFolding prefix clock")
    cases = {r["case_id"]:r for r in doc["rows"]}
    rows = sorted(cfg["registered"],key=lambda r:r["case_id"])
    if {r["case_id"] for r in rows}!=set(cases):
        raise ValueError("prefix membership mismatch")
    keys,observed = [],[]
    for item in rows:
        case = item["case_id"]
        r = cases[case]
        if r["origin_time_ps"]!=item["origin_time_ps"] or [t["target"] for t in r["tasks"]]!=[0,1]:
            raise ValueError("changed origin or atom-pair order")
        observed.extend(np.asarray(r["observed_nm"]).T)
        keys.extend((case,i) for i in (0,1))
    return cfg,cases,keys,hold_prefix(observed)


def truth_for(cfg,keys):
    ref = cfg["evaluator"]
    if digest(Path(ref["path"]))!=ref["sha256"]:
        raise ValueError("frozen evaluation target changed")
    labels = json_file(Path(ref["path"]))
    if labels["unit"]!="nm" or labels["relative_times_ps"]!=list(range(200,16001,200)):
        raise ValueError("wrong future leads or unit")
    table = {r["case_id"]:np.asarray(r["future_nm"]) for r in labels["rows"]}
    if set(table)!={k for k,_ in keys} or any(x.shape!=(80,2) or not np.isfinite(x).all() for x in table.values()):
        raise ValueError("incomplete FastFolding references")
    return np.array([table[k][:,i] for k,i in keys])


def check_clock(cfg,cases,keys,observed):
    # Translation of absolute simulation origin must not alter the held indices or future reads.
    expected = np.r_[np.repeat(np.arange(10),2),10]
    for r in cfg["registered"]:
        origin = r["origin_time_ps"]
        for shift in (0,1234000):
            real = np.arange(-2000,1,200)+origin+shift
            fine = np.arange(-2000,1,100)+origin+shift
            idx = np.searchsorted(real,fine,side="right")-1
            read = origin+shift+np.arange(100,16001,100)
            assert np.array_equal(idx,expected) and np.array_equal(read[1::2]-origin-shift,np.arange(200,16001,200))
    true_prefix = np.stack([np.array(cases[k]["observed_nm"])[:,i] for k,i in keys])
    if not np.array_equal(true_prefix[:,expected],observed):
        raise ValueError("derived prefix accesses a later observation")
    return dict(origins=len(cfg["registered"]),absolute_origin_shifts_ps=[0,1234000],actual_frames=11,held_frames=10,
                first_read_ps=200,last_read_ps=16000,internal_steps=160)


def control_replay(dest, ctx):
    cfg,cases,keys,observed = ctx
    tick = perf_counter()
    fit = json_file(OLD.with_suffix(".fit.json"))
    models = [{arm:previous.restore_state(v) for arm,v in spec.items()} for spec in fit["per_target"]]
    results = {k:previous.predict_prefix(v,models,width=11,horizon=80) for k,v in cases.items()}
    end = perf_counter()
    targets = truth_for(cfg,keys)
    old = {(r["case_id"],r["target"]):r for r in rows_file(OLD.with_suffix(".raw.json.gz"))}
    groups = {r["case_id"]:(r["run_directory_name"],r["protein_group"]) for r in cfg["registered"]}
    arms = len(results[keys[0][0]][0])
    rows = []
    for (k,i),truth in zip(keys,targets,strict=True):
        values = {arm:[_mean_crps(path,truth) for path in paths] for arm,paths in results[k][i].items()}
        source,group = groups[k]
        rows.append(dict(case_id=k,target=i,source=source,group=group,scores_nm=values))
    delta = previous.verify_scores(rows,list(old.values()))
    scores = previous.summarize(rows)
    _write(dest/"controls.json",dict(config_sha256=digest(dest/"config.json"),verified=delta,arms=arms,
        clock=check_clock(*ctx),projection_and_generation_s=end-tick,scoring_s=perf_counter()-end,**scores,failures=[]))


def path_digest(array):
    return sha256(np.ascontiguousarray(array,dtype="<f8").tobytes()).hexdigest()


def run_seed(dest,ctx,seed,*,check=False):
    cfg,cases,keys,prefix = ctx
    if seed not in TRAIN:
        raise ValueError("unregistered training seed")
    model_path = Path(cfg["training"])
    models,norms = trainer.load_ensemble(model_path,seed=seed)
    if norms["T04"]!=cfg["normalization"] or cfg["physical_scale"]!=1.:
        raise ValueError("normalization must come from the ATLAS fitting checkpoint")
    # Frozen linear is identical across all three fits. Execute it once.
    if seed!=TRAIN[0]:
        models.pop(("frozen_linear",0))
    output, signatures, clocks = {},{},{}
    for (arm,fit_seed),model in models.items():
        forecasts,hashes = [],[]
        start = perf_counter()
        for rollout_seed in SEEDS:
            eps = fine_innovations(keys,rollout_seed)
            path = generate_physical(model,"T04",prefix,eps,norms,scale=1.)
            if path.shape!=(len(keys),32,160) or np.any(path<=0):
                raise ValueError("neural generated out-of-support distance")
            sampled = read_native_leads(path)
            hashes.append([path_digest(p) for p in path])
            forecasts.append(sampled)
        clocks[arm] = perf_counter()-start
        output[arm] = forecasts
        signatures[arm] = hashes
    report = dict(config_sha256=digest(dest/"config.json"),model_registry_sha256=digest(model_path/f"seed_{seed}.json"),
        model_hashes=json_file(model_path/f"seed_{seed}.json")["hashes"],training_seed=seed,keys=keys,
        ranges_nm={a:[float(np.min(v)),float(np.max(v))] for a,v in output.items()},
        full_160_step_path_hashes_by_innovation_seed=signatures,seconds_by_arm=clocks)
    fname = dest/f"forecast_{seed}.json"
    if check:
        archived = json_file(fname)
        for k in ("config_sha256","model_registry_sha256","model_hashes","training_seed","ranges_nm",
                  "full_160_step_path_hashes_by_innovation_seed"):
            if archived[k]!=report[k]:
                raise ValueError(f"pre-reference replay differs for {seed}: {k}")
        if keys != [tuple(k) for k in archived["keys"]]:
            raise ValueError("sealed identities differ")
    else:
        _write(fname,report)
    return output


def evaluate(dest,ctx):
    cfg,cases,keys,prefix = ctx
    start = perf_counter()
    # Restore every forecast before opening any target in this scoring process.
    forecasts = {s:run_seed(dest,ctx,s,check=True) for s in TRAIN}
    end = perf_counter()
    truth = truth_for(cfg,keys)
    originals = {(r["case_id"],r["target"]):r for r in rows_file(OLD.with_suffix(".raw.json.gz"))}
    raw = []
    for i,k in enumerate(keys):
        current = originals[k].copy()
        scores = dict(current["scores_nm"])
        for s,bank in forecasts.items():
            for name,paths in bank.items():
                arm = name if name=="frozen_linear" else f"{name}_{s}"
                scores[arm] = [_mean_crps(p[i],truth[i]) for p in paths]
        for arm in trainer.ARMS:
            scores[arm] = [v for s in TRAIN for v in scores[f"{arm}_{s}"]]
        raw.append(dict(current,scores_nm=scores))
    scores = previous.summarize(raw)
    control = json_file(dest/"controls.json")
    if control["config_sha256"]!=digest(dest/"config.json") or any(abs(scores["equal_protein_mean"][a]-v)>1e-12
            for a,v in control["equal_protein_mean"].items()):
        raise ValueError("restored original source weighting differs")
    raw_path = dest/"scores.json"
    _write(raw_path,dict(rows=raw,config_sha256=digest(dest/"config.json"),seeds=SEEDS,training_seeds=TRAIN))
    _write(dest/"summary.json",dict(schema=cfg["schema"],windows=42,instances=len(keys),
        input_sha256={p.name:digest(p) for p in [dest/"config.json",dest/"controls.json",raw_path]+
            [dest/f"forecast_{s}.json" for s in TRAIN]},**scores,clocks=dict(replay_before_truth_s=end-start,score_s=perf_counter()-end),
        generated_sha256_sets=3*len(keys)*(len(trainer.ARMS)*len(TRAIN)+1),training_on_fastfolding_s=0,
        source_counts=dict(Counter(v["run_directory_name"] for v in cfg["registered"])),failures=[]))


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("freeze","controls","forecast","evaluate"))
    ap.add_argument("--out",type=Path,default=DEST)
    ap.add_argument("--model",type=Path,default=MODEL)
    ap.add_argument("--seed",type=int)
    args = ap.parse_args()
    torch.set_num_threads(1)
    dest = args.out
    if args.stage=="freeze":
        _write(dest/"config.json",register(args.model))
        return
    try:
        ctx = setup(dest)
        if args.stage=="controls":
            control_replay(dest,ctx)
        elif args.stage=="forecast":
            run_seed(dest,ctx,args.seed)
        else:
            evaluate(dest,ctx)
    except Exception:
        _write(dest/f"{args.stage}_{args.seed}_failure.json",dict(error=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
