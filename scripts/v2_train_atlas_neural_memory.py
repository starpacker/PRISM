"""Fit a shared physically typed stochastic kernel to four registered ATLAS tasks, exclusively on R1."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import time
import tomllib
import traceback

import numpy as np
import torch

from prism.v2 import atlas
from prism.v2.neural_memory import PHYSICAL_TYPES, TypedScalarMemory
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_rotamer as rot
from scripts import v2_benchmark_atlas_shared_kernel as kernel
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_benchmark_atlas_rotamer_context import publish

BASE = coverage.DEST
PARENT = BASE / "atlas_shared_noise_v1"
SIDE = BASE / "atlas_t03_rotamer_v1/config.json"
SCALE = BASE / "atlas_shared_kernel_v1/fit.json"
ARMS = ("four_one", "four_multi", "four_markov", "three_multi")
TRAIN_SEEDS = (20261231, 20270101, 20270102)
FAMILIES = ("T02", "T04", "T11", "T03")
BATCH = 192
N_ONE = 128
N_MULTI = 96
LEADS = (1, 2, 5, 10, 20, 35, 50)
HASH = coverage._digest


def parent_parameters(state):
    drift, noise, decay = None, [], None
    for family in FAMILIES[:3]:
        p = state["parameters"][family + "/shared_drift_calibrated_noise"]["state"]
        a, b, intercept = np.ravel(p["coef"])
        scale, mean = p["scale"][0], p["mean"][0]
        coefficients = [a, b, intercept * scale + (1 - a - b) * mean]
        if drift is not None and (coefficients != drift or decay != p["decay"]):
            raise ValueError("the three learned anchor drifts must agree")
        drift, decay = coefficients, p["decay"]
        noise.append(float(np.asarray(p["noise"]).item() * scale))
    return dict(drift=drift, scales=noise, decay=decay)


def register():
    sides = json.loads(SIDE.read_bytes())
    base = json.loads((PARENT/"fit.json").read_bytes())
    sources = (SIDE, SCALE, PARENT/"fit.json", PARENT/"summary.json",
               kernel.REGISTRY.with_suffix(".config.json"), kernel.REGISTRY.with_suffix(".coverage.json"),
               controls.FROZEN_CONFIG, Path(__file__), Path("prism/v2/neural_memory.py"),
               Path(kernel.__file__), Path(rot.__file__), Path(controls.__file__),
               Path("prism/v2/operators.py"), Path("prism/v2/atlas.py"), Path("prism/data.py"))
    training = [c for c in sides["cases"] if c["track"] == "train"]
    if len(training) != 30 or len({c["cluster"] for c in training}) != 30 or any(c["replica"] != 1 for c in training):
        raise ValueError("requires exactly the original 30 independent training R1 trajectories")
    norms = dict(base["normalizations"], T03=base["normalizations"]["T02"])
    return dict(schema="prism-typed-neural-memory-v1", sources={str(p):HASH(p) for p in sources},
                commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                training=training, anchors=parent_parameters(base), normalizations=norms, arms=ARMS,
                train_seeds=TRAIN_SEEDS, families=FAMILIES, physical_types=PHYSICAL_TYPES,
                estimator="one shared width-12 tanh drift and log-diffusion residual, initialized to the R1-only calibrated additive kernel; learnable shared EMA decay",
                memory="2 dynamic scalars per encoded component (current and previous EMA); Markov uses current only",
                ablations="four_one: one-step Gaussian NLL; four_multi: continue same checkpoint by paired-draw multilead CRPS; four_markov: remove EMA before fitting both stages; three_multi: no T03 training data",
                normalization="The original three R1-only channel normalizations are frozen. Both main- and side-chain torsions use the original backbone sin/cos units and static physical type. No side-chain-fitted constants in three_multi.",
                schedule=dict(batch=BATCH, one_steps=N_ONE, multi_steps=N_MULTI, leads=LEADS, independent_draws=2,
                              optimizer="Adam", one_lr=.006, multi_lr=.002, gradient_norm_limit=2.,
                              sampling="equal mass per family, cyclic seeded reshuffle without replacement within each type; 192 windows per update in every arm",
                              selection="fixed final step, only R1 windows; no early stopping or development-based selection"),
                eval="original matched T02/T04/T11 and complete T03, all original model-sampling seeds; separate replicas and unseen clusters. Paired neural arms and frozen R1 linear, strong VAR and event/direct references.",
                torch_version=str(torch.__version__), python_version=platform.python_version(), device="CPU")


def sidechain_windows(root, cases, norm):
    arrays = []
    for c in cases:
        if c["track"] != "train" or c["replica"] != 1:
            raise ValueError("only training R1 may contribute side-chain examples")
        rep, stride = kernel.geometry(root,c)
        full = atlas.build_structure(rep,np.arange(0,rep.n_frames,stride))
        traces = []
        for query in c["queries"]:
            theta, _ = rot.read_trace(full,query)
            z = controls.encode("T02",theta)
            for ch in range(2):
                traces.append((query["id"],ch,z[:,ch]))
        traces.sort(key=lambda t:t[:2])
        starts = np.arange(0,full.n_frames-70,controls.FIT_HOP)
        offset = int.from_bytes(sha256(f"{c['system']}|T03".encode()).digest()[:4],"little")
        assignment = (np.arange(len(starts)) + offset) % len(traces)
        for j, (_, ch, arr) in enumerate(traces):
            raw = arr[starts[assignment == j, None]+np.arange(71)]
            arrays.append((raw-norm["location"][ch])/norm["scale"][ch])
    return np.concatenate(arrays)


def prepare(root, cfg, dest):
    cases = json.loads(controls.FROZEN_CONFIG.read_bytes())["cases"]
    cases = [(c,None) for c in cases if c["track"]=="train"]
    registry = json.loads(kernel.REGISTRY.with_suffix(".config.json").read_bytes())
    pairs,norms,counts = kernel.balanced_windows(root,cases,registry["t11_protocol"])
    parent = json.loads(SCALE.read_bytes())
    if norms != parent["normalizations"] or counts != parent["training"]:
        raise ValueError("three-task training identities or normalizations differ from frozen scalar-kernel control")
    arrays = {f: np.concatenate(pair,axis=1)[...,0] for f,pair in pairs.items()}
    arrays["T03"] = sidechain_windows(root,cfg["training"],cfg["normalizations"]["T03"])
    if (any(v.shape != (5610,71) or not np.isfinite(v).all() for v in arrays.values())
            or set(arrays)!=set(FAMILIES)):
        raise ValueError("training requires the same 5,610 scalar windows per family")
    publish(dest/"training.npz",lambda p: np.savez_compressed(p,**arrays))
    return dict(rows={k:len(v) for k,v in arrays.items()}, per_source=counts, sidechain_windows_per_source=187,
                payload_sha256=HASH(dest/"training.npz"), content_sha256={k:sha256(v.tobytes()).hexdigest() for k,v in arrays.items()})


def batches(arrays, families, n_batches, seed):
    """Keep family exposure exactly equal and make optimization length independent of family count."""
    rng = np.random.default_rng(seed)
    per = BATCH // len(families)
    if per*len(families) != BATCH:
        raise ValueError("family count does not divide the registered update budget")
    selections = {}
    for name in families:
        steps = per*n_batches
        n = len(arrays[name])
        selections[name] = np.concatenate([rng.permutation(n) for _ in range((steps+n-1)//n)])[:steps].reshape(n_batches,per)
    for step in range(n_batches):
        sampled = torch.cat([arrays[f][selections[f][step]] for f in families])
        tags = torch.tensor(np.repeat([PHYSICAL_TYPES[f] for f in families],per),dtype=torch.long)
        yield sampled,tags


def optimize(model,arrays,families,seed,*,multi):
    steps, rate = (N_MULTI,.002) if multi else (N_ONE,.006)
    optimizer = torch.optim.Adam(model.parameters(),lr=rate)
    generator = torch.Generator().manual_seed(seed+41)
    losses = []
    started = time.perf_counter()
    for data,tags in batches(arrays,families,steps,seed+int(multi)*131):
        prefix, future = data[:,:21],data[:,21:]
        if multi:
            noise = torch.randn((len(prefix),2,50),generator=generator,dtype=prefix.dtype)
            paths = model.rollout(prefix,tags,noise)[:,:,[t-1 for t in LEADS]]
            truth = future[:,[t-1 for t in LEADS]]
            loss = (paths-truth[:,None]).abs().mean() - .5*(paths[:,0]-paths[:,1]).abs().mean()
        else:
            current,past = model.initialize(prefix)
            mu,sigma = model.parameters_at(current,past,model.types(tags),model.scales[tags])
            loss = (.5*((future[:,0]-mu)/sigma).square()+sigma.log()).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
    if not np.isfinite(losses).all():
        raise ValueError("nonfinite training loss")
    return dict(losses=losses, updates=steps, windows=steps*BATCH, seconds=time.perf_counter()-started)


def save_model(dest,name,seed,model,cfg_hash,training_hash,diagnostics):
    path=dest/f"{name}_{seed}.pt"
    publish(path,lambda p: torch.save(dict(state=model.state_dict(),memory=model.memory,config_sha256=cfg_hash,
                training_sha256=training_hash, arm=name,seed=seed,training=diagnostics),p))


def train(dest,cfg,seed):
    if seed not in TRAIN_SEEDS:
        raise ValueError("training seed was not registered")
    cfg_hash = HASH(dest/"config.json")
    data_hash = HASH(dest/"training.npz")
    metadata = json.loads((dest/"training.json").read_bytes())
    if data_hash!=metadata["payload_sha256"] or metadata["config_sha256"]!=cfg_hash:
        raise ValueError("unbound training arrays")
    with np.load(dest/"training.npz") as z:
        arrays={k:torch.from_numpy(z[k]) for k in z.files}
    groups=(("four_multi",FAMILIES,True),("four_markov",FAMILIES,False),("three_multi",FAMILIES[:3],True))
    summary_path = dest/f"seed_{seed}.json"
    if summary_path.exists():
        load_ensemble(dest, seed=seed)
        return
    times={}
    for arm,families,memory in groups:
        # All arms with this training seed share initial residual weights and the RNG stream.
        torch.manual_seed(seed)
        model=TypedScalarMemory(**cfg["anchors"],memory=memory)
        def restore_saved(name):
            source = torch.load(dest/f"{name}_{seed}.pt",map_location="cpu",weights_only=True)
            if (source["config_sha256"],source["training_sha256"],source["arm"],source["seed"]) != (cfg_hash,data_hash,name,seed):
                raise ValueError("partial fit belongs to a different frozen training run")
            model.load_state_dict(source["state"])
            return source["training"]
        if (dest/f"{arm}_{seed}.pt").exists():
            diagnostics = restore_saved(arm)
            step1, multistep = diagnostics["one"], diagnostics["multi"]
        else:
            if arm=="four_multi" and (dest/f"four_one_{seed}.pt").exists():
                diagnostics = restore_saved("four_one")
                step1 = diagnostics["one"]
            else:
                step1=optimize(model,arrays,families,seed,multi=False)
                diagnostics=dict(one=step1,families=families, trainable_parameters=sum(p.numel() for p in model.parameters()))
                if arm=="four_multi":
                    save_model(dest,"four_one",seed,model,cfg_hash,data_hash,diagnostics)
            multistep=optimize(model,arrays,families,seed,multi=True)
            diagnostics.update(multi=multistep, learned_decay=model.decay_logit.sigmoid().item() if memory else None)
            save_model(dest,arm,seed,model,cfg_hash,data_hash,diagnostics)
        times[arm]=dict(one_s=step1["seconds"],multi_s=multistep["seconds"],
                        final_train_loss=multistep["losses"][-1],learned_decay=diagnostics["learned_decay"])
        print("saved",arm,seed,flush=True)
    coverage._write(dest/f"seed_{seed}.json",dict(results=times,seed=seed,
                  hashes={a:HASH(dest/f"{a}_{seed}.pt") for a in ARMS},failures=[]))


def load_ensemble(dest,seed=None):
    dest=Path(dest)
    cfg=json.loads((dest/"config.json").read_bytes())
    check=HASH(dest/"config.json")
    metadata=json.loads((dest/"training.json").read_bytes())
    models={("frozen_linear",0):TypedScalarMemory(**cfg["anchors"],memory=True).eval()}
    for s in TRAIN_SEEDS if seed is None else (seed,):
        registered=json.loads((dest/f"seed_{s}.json").read_bytes())["hashes"]
        for arm in ARMS:
            path=dest/f"{arm}_{s}.pt"
            if HASH(path)!=registered[arm]:
                raise ValueError("training checkpoint changed")
            state=torch.load(path,map_location="cpu",weights_only=True)
            if (state["config_sha256"]!=check or state["training_sha256"]!=metadata["payload_sha256"]
                    or (state["arm"],state["seed"])!=(arm,s)):
                raise ValueError("wrong physical memory checkpoint")
            model=TypedScalarMemory(**cfg["anchors"],memory=state["memory"])
            model.load_state_dict(state["state"])
            models[arm,s]=model.eval()
    return models,cfg["normalizations"]


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","prepare","train"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seed",type=int)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dest=args.out
    dest.mkdir(exist_ok=True,parents=True)
    start=time.perf_counter()
    try:
        if args.stage=="freeze":
            coverage._write(dest/"config.json",register())
        else:
            cfg=json.loads((dest/"config.json").read_bytes())
            if any(HASH(Path(p))!=digest for p,digest in cfg["sources"].items()):
                raise ValueError("registered physical sources or training code changed")
            if args.stage=="prepare":
                root=Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
                info=prepare(root,cfg,dest)
                coverage._write(dest/"training.json",dict(info,config_sha256=HASH(dest/"config.json"),
                                seconds=time.perf_counter()-start,failures=[]))
            else:
                train(dest,cfg,args.seed)
        print(args.stage, args.seed, "seconds", round(time.perf_counter()-start,3),flush=True)
    except Exception:
        coverage._write(dest/f"{args.stage}.{args.seed}.failure.{time.time_ns()}.json",dict(error=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
