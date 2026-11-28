"""Separate shared physical drift from the innovation scale on the corrected three-task registry."""
from argparse import ArgumentParser
from dataclasses import replace
import gzip
import json
from pathlib import Path
import subprocess
import time
import tomllib
import traceback

import numpy as np
from scipy.optimize import minimize_scalar

from prism.memory import discounted_past
from prism.v2.multistep_memory import _marginal_crps
from scripts import v2_benchmark_atlas_shared_kernel as kernel
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_replay_atlas_context import restore_model


PARENT = Path("results/benchmark/atlas_shared_kernel_v1")
TRANSFER = ("shared_drift_family_noise", "family_drift_shared_noise", "shared_drift_calibrated_noise")


def transfer_noise(drift, donor):
    """Exchange scalar innovations in their common input units, preserving all mean dynamics."""
    if drift.decay != donor.decay or drift.observed_frames != donor.observed_frames:
        raise ValueError("decay and available histories must match")
    a, b = drift.transition, donor.transition
    if a.noise.shape != (1,1) or b.noise.shape != (1,1) or np.any(a.scale <= 0) or np.any(b.scale <= 0):
        raise ValueError("uncalibrated scalar transitions")
    noise = np.copysign(np.abs(b.noise) * b.scale / a.scale, a.noise)
    return replace(drift, transition=replace(a, noise=noise))


def calibrate(base, x, y):
    t = base.transition
    observed = (x[:,:,0] - t.mean.item()) / t.scale.item()
    past = discounted_past(observed.T, base.decay)[-1]
    initial = np.column_stack((past, observed[:,-1]))
    leads = trial.CONTACT_REFINE_LEADS
    target = (y[:, np.asarray(leads)-1, 0] - t.mean.item()) / t.scale.item()
    start = np.log(abs(t.noise.item()))

    def objective(log_sigma):
        return _marginal_crps(np.r_[t.coef[:,0], log_sigma], decay=base.decay, initial_state=initial,
                              targets=target, leads=leads)

    result = minimize_scalar(objective, bounds=(start-8, start+8), method="bounded", options=dict(xatol=1e-7))
    if not result.success or not np.isfinite(result.fun) or result.fun > objective(start)+1e-10:
        raise ValueError("R1 fixed-drift innovation calibration failed")
    noise = np.copysign(np.exp(result.x), t.noise)
    return replace(base,transition=replace(t,noise=noise)), dict(windows=len(x), shared_sigma=abs(t.noise.item()),
                    calibrated_sigma=abs(noise.item()), before=objective(start), after=result.fun, evaluations=result.nfev)


def build_state(parent, pairs):
    states = dict(parent["parameters"])
    shared = restore_model(states["shared/multi"]["state"], controls.RIDGE)
    routes, diagnostics = {}, {}
    for family in kernel.FAMILIES:
        original = restore_model(states[family+"/multi"]["state"], controls.RIDGE)
        calibrated, diag = calibrate(shared,*pairs[family])
        diagnostics[family] = diag
        new = (transfer_noise(shared,original), transfer_noise(original,shared), calibrated)
        routes[family] = dict(shared_multi="shared/multi", separate_multi=family+"/multi")
        for arm,model in zip(TRANSFER,new,strict=True):
            key = family+"/"+arm
            t = model.transition
            states[key] = dict(state=dict(observed_frames=model.observed_frames, decay=model.decay,
                               **{name:getattr(t,name).tolist() for name in ("mean","scale","coef","noise")}))
            routes[family][arm] = key
    return dict(parameters=states, normalizations=parent["normalizations"], routes=routes, diagnostics=diagnostics)


def summarize(rows):
    values = controls.summarize(rows)
    contrasts = {}
    rng = np.random.default_rng(controls.BOOTSTRAP_SEED)
    for role, groups in values.items():
        contrasts[role] = {}
        for family in kernel.FAMILIES:
            group = groups[family]
            n = group["shared_multi"]["clusters"]
            idx = rng.integers(n,size=(5000,n))
            compared = {}
            for arm in TRANSFER:
                for other in ("shared_multi","separate_multi"):
                    d = np.subtract(group[arm]["cluster_scores"],group[other]["cluster_scores"])
                    compared[arm+"-"+other] = dict(mean=float(d.mean()),ci95=np.quantile(d[idx].mean(axis=1),[.025,.975]).tolist())
            contrasts[role][family] = compared
    return values, contrasts


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    dest = parser.parse_args().out
    cases, protocol, reference, sources = kernel.sources()
    p = {key:PARENT/name for key,name in (("summary","summary.json"),("fit","fit.json"),("raw","raw.json.gz"))}
    parent_summary = json.loads(p["summary"].read_bytes())
    if (coverage._digest(p["summary"]) != "c264cda500bc08f09742967a955f1451030cdc982f9bebf8355c1d61fbc43521"
            or parent_summary["fit_sha256"] != coverage._digest(p["fit"]) or parent_summary["raw_sha256"] != coverage._digest(p["raw"])):
        raise ValueError("shared-kernel comparator changed")
    sources.update({str(path):coverage._digest(path) for path in p.values()})
    dest.mkdir(exist_ok=False,parents=True)
    coverage._write(dest/"config.json",dict(schema="prism-shared-physical-noise-v1",parents=sources,
        interventions=list(TRANSFER), seed=controls.BOOTSTRAP_SEED, scope="same 30 R1 clusters and 962 common development starts",
        calibration="one positive innovation scale per observable type on R1, shared multi-step drift frozen, "
                    "same standardized marginal CRPS and lead grid; no evaluation outcomes or task identifier as input",
        code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        code_sha256={str(f):coverage._digest(f) for f in (Path(__file__),Path(kernel.__file__))}))
    tick = time.perf_counter()
    try:
        root = Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
        parent = json.loads(p["fit"].read_bytes())
        training = [(c,r) for c,r in cases if c["track"]=="train"]
        evaluation = [(c,r) for c,r in cases if c["track"]!="train"]
        pairs, norms, counts = kernel.balanced_windows(root,training,protocol)
        if norms != parent["normalizations"] or counts != parent["training"]:
            raise ValueError("changed R1 normalization or balancing")
        state = build_state(parent,pairs)
        coverage._write(dest/"fit.json",state)
        fit_s = time.perf_counter()-tick
        state = json.loads((dest/"fit.json").read_bytes())
        rows = kernel.evaluate(root,evaluation,protocol,state,reference,family_routes=state["routes"])
        with gzip.open(p["raw"],"rt") as handle:
            old = {controls._window_key(r):r for r in json.load(handle)}
        parity = 0
        for row in rows:
            before = old.pop(controls._window_key(row))
            for arm in ("shared_multi","separate_multi"):
                if (row["seeded"][arm]!=before["seeded"][arm] or row["path_digests"][arm]!=before["path_digests"][arm]):
                    raise ValueError("parent scores or paths changed")
                parity += len(row["seeded"][arm])
        if old:
            raise ValueError("parent still contains unmatched windows")
        with (dest/"raw.json.gz").open("xb") as out, gzip.GzipFile(fileobj=out, mode="wb",mtime=0) as handle:
            handle.write(json.dumps(rows,allow_nan=False,separators=(",",":")).encode())
        examples = kernel.replay(root,evaluation,protocol,state,rows,family_routes=state["routes"])
        coverage._write(dest/"replay.json",dict(results=examples,exact_parent_paths_and_scores=parity,failures=[]))
        scores,paired = summarize(rows)
        coverage._write(dest/"summary.json",dict(scores=scores,paired=paired,windows=len(rows),fit_s=fit_s,
            wall_s=time.perf_counter()-tick,failures=[],hashes={k:coverage._digest(dest/k) for k in ("config.json","fit.json","raw.json.gz","replay.json")}))
    except Exception:
        coverage._write(dest/"failure.json",dict(error=traceback.format_exc(),elapsed_s=time.perf_counter()-tick))
        raise
    print(dest/"summary.json",coverage._digest(dest/"summary.json"),flush=True)


if __name__=="__main__":
    main()
