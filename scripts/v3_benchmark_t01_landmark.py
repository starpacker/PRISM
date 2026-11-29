"""Score executable T01 landmark variables against matched histories and supports."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mdtraj as md
import numpy as np

from prism.v2 import atlas
from prism.v2.operators import execute
from prism.v2.query_projector import _operand_supports
from prism.v2.relational_dynamics import chart
from prism.v3.physical_var import generate_scalar_mixed
from prism.v3.t01_landmark import choose_landmarks, direct_paths, fit_direct, fit_pooled_var, triangle_coordinates
from scripts import v3_rollout_atlas_q3_memory as original
from scripts import v3_replay_t04_region as serialization
from scripts.v2_p2_atlas import crps


q3, native = original.q3, original.q3.base
readz, write, digest = original.READZ, original.WRITE, original.DIGEST
DEST = original.DEST.with_name("atlas_v3_t01_landmark_v1")
CONFIG, TRAIN, PREFIX, FIT, SEAL, LABELS, SCORES, SUMMARY, AUDIT = (DEST/n for n in (
    "config.json", "train.json.gz", "prefixes.json.gz", "fit.json.gz", "forecast.json.gz", "labels.json.gz",
    "scores.json.gz", "summary.json", "audit.json"))
TRIANGLES = ("landmark", "swap")
HISTORY = ("H1", "H2", "H3", "H4", "H5", "H21")
METHODS = {
    "rollout": ("landmark", "swap", "H3", "H5", "target_best", "H21", "persistence"),
    "representation": ("landmark", "swap", "H3", "H5", "target_best", "H21", "static"),
}


def freeze():
    protocol, _ = native.protocols()
    train, dev = original.tracked_cases()
    source = (Path(__file__), Path(original.__file__), Path(native.__file__), Path(serialization.__file__),
              Path("prism/v3/t01_landmark.py"), Path("prism/v3/mixed_history_var.py"), Path("prism/v3/physical_var.py"),
              Path("prism/v2/relational_dynamics.py"), Path("prism/v2/atlas.py"), Path("prism/data.py"),
              Path("prism/v2/query_projector.py"), Path("prism/v2/operators.py"), Path(crps.__code__.co_filename),
              native.CONFIG, native.PROTOCOLS, native.CANONICAL)
    if CONFIG.exists():
        raise FileExistsError(CONFIG)
    identity = ("system", "track", "replica", "cluster", "seq_hash", "xtc", "xtc_stat", "pdb_sha256")
    digest_rank = sorted((c["cluster"] for c in train), key=lambda k: sha256(f"20261129:{k}".encode()).digest())
    calibration = digest_rank[::5]
    write(CONFIG, dict(commit=q3.support.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in source},
        train=[{k: c[k] for k in identity} for c in train], dev=[{k: c[k] for k in identity} for c in dev],
        calibration=calibration, model_train=sorted(set(digest_rank)-set(calibration)), identity=list(identity),
        track_clusters=dict(Counter(c["track"] for c in dev)), methods=METHODS,
        width=21, horizon=protocol["horizon_frames"], dt=protocol["stride_ns"], grid=protocol["window_grid"],
        draws=protocol["rollout_samples"], seeds=protocol["seeds"], ridge=protocol["ridge"], separation=4,
        bootstrap_seed=20261129, bootstrap_draws=5000, effect=.05,
        persistent_bytes=dict(landmark=40,swap=40,H3=24,H5=40,H21=168,persistence=8,target_best_max=40),
        selection="Freeze a PDB-only midpoint C-alpha with four-position endpoint exclusion. The control fixes the "
                  "original target endpoints and substitutes a different four-position-separated landmark minimizing "
                  "static spoke-length mismatch. No region selection uses rollout labels. Direct-probe static control "
                  "uses the same target past and inputs two fixed reference triangle shape scalars.",
        state="Target history H3 plus two one-frame triangle shape variables is 40 B; "
              "d normalized by the static target distance, (x+y)/d-1>=0, (1+(x-y)/d)/2 in [0,1]. "
              "All candidates generate physical scalar queues; geometry chart transforms are temporary. "
              "Use original persistence, target H3/H5, R1-calibrated target H1–H5, and H21 larger-storage reference.",
        scoring="Original T01 distance, 21/50 frames, native 0.1 ns clock, 71-frame stride and empirical nm CRPS. "
                "96 R1 clusters fit both pooled dynamics and a separate 50-lead direct probe. The disjoint 24 R1 "
                "clusters set residual widths and pick target-only histories. Test three frozen development tracks "
                "separately. Seal all path hashes before reading any development future. Nonnegative triangle "
                "excess uses a 1e-6 inward numerical floor. Final confirmation is excluded."))


def registered():
    cfg = native.read(CONFIG)
    if any(digest(Path(p)) != h for p, h in cfg["sources"].items()):
        raise ValueError("frozen T01 landmark experiment inputs changed")
    train, dev = original.tracked_cases()
    for label, cases in (("train", train), ("dev", dev)):
        if [{k: c[k] for k in cfg["identity"]} for c in cases] != cfg[label]:
            raise ValueError("T01 development or training trajectory identity changed")
    return cfg, train, dev


def project(job):
    cfg, case, phase = job
    tick = perf_counter()
    root = native.deploy.source_root()
    rep, stride = native.kernel.geometry(root, case)
    n = (rep.n_frames-1)//stride+1
    origins = np.arange(cfg["grid"]["first_end_frame"], n-cfg["horizon"], cfg["grid"]["spacing_frames"])
    past_indices = origins[:, None] - np.arange(cfg["width"]-1, -1, -1)
    next_indices = origins[:, None] + np.arange(1,cfg["horizon"]+1)
    indices = {"train": np.arange(n), "prefix": past_indices.ravel(), "labels": next_indices.ravel()}[phase]
    if np.any(np.diff(indices) <= 0):
        raise ValueError("original distance windows no longer preserve strictly ordered samples")
    obs = atlas.build_structure(rep, indices*stride)
    ca = np.flatnonzero(obs.atom_name == "CA")
    ref = replace(obs, xyz_nm=md.load_pdb(str(root/case["pdb"])).xyz.astype(float))
    protocol = native.protocols()[0]
    results = {}
    for i in range(2):
        task = native.task_for(protocol, i, len(ca), 300)
        if (task.protocol.history_frames, task.horizon_frames, task.protocol.stride_ns) != (cfg["width"], cfg["horizon"], cfg["dt"]):
            raise ValueError("registered T01 clock or observed cutoff changed")
        target = execute(task.observable, obs)
        static = float(execute(task.observable, ref)[0])
        if static <= 0. or np.any(target <= 0.) or not np.isfinite(target).all():
            raise ValueError("invalid target distance or reference")
        row = dict(task=task.hash, reference=static)
        if phase == "labels":
            row["target"] = target.reshape(len(origins), cfg["horizon"]).tolist()
            results[task.id] = row
            continue
        supports = tuple(_operand_supports(task.observable, ref))
        a, b = [int(np.searchsorted(ca, group[0])) for group in supports]
        if any(len(group) != 1 or ca[j] != group[0] for group,j in zip(supports,(a,b),strict=True)):
            raise ValueError("triangle support is not the registered T01 singleton C-alpha pair")
        first, second = choose_landmarks(ref.xyz_nm[0, ca], (a,b), separation=cfg["separation"])
        names = lambda indices: [[str(ref.chain_id[j]), int(ref.residue_index[j]), "CA"] for j in ca[list(indices)]]
        row.update(target=target.tolist(), triangles={}, static_shape={}, support={})
        for arm, c in zip(TRIANGLES,(first,second),strict=True):
            def calculate(pos, target_length):
                left, right = [np.linalg.norm(pos[:, ca[j]]-pos[:, ca[c]], axis=-1) for j in (a,b)]
                return triangle_coordinates(np.column_stack((target_length, left, right)))[:, 1:]
            row["triangles"][arm] = calculate(obs.xyz_nm, target).tolist()
            row["static_shape"][arm] = calculate(ref.xyz_nm, [static])[0].tolist()
            row["support"][arm] = names((a,b,c))
        results[task.id] = row
    if native.coverage._tag(rep.path) != case["xtc_stat"]:
        raise ValueError("T01 trajectory changed during the sealed projection")
    return dict(identity=original.identify(case), cluster=case["cluster"], origins=origins.tolist(), queries=results,
                seconds=perf_counter()-tick)


def collect(phase, workers):
    cfg, train, dev = registered()
    q3.committed(CONFIG)
    if phase == "labels":
        checked()
    rows = train if phase == "train" else dev
    tick = perf_counter()
    output = q3.support.parallel(project, ((cfg, c, phase) for c in rows), workers)
    n = sum(len(r["origins"])*len(r["queries"]) for r in output)
    if n != (3360 if phase == "train" else 3108):
        raise ValueError("T01 projection changed the original registered development denominator")
    q3.seal({"train":TRAIN, "prefix":PREFIX, "labels":LABELS}[phase], dict(config=digest(CONFIG), rows=output,
             windows=n, wall_s=perf_counter()-tick, worker_s=sum(r["seconds"] for r in output)))


def histories(cfg, query, origins):
    lookback = origins[:,None] - np.arange(cfg["width"]-1,-1,-1)
    target = np.asarray(query["target"])[lookback]
    physical = {a: np.asarray(query["triangles"][a])[lookback[:, -1]] for a in TRIANGLES}
    return target, physical


def features(target, extra, query, arm):
    h = int(arm[1:]) if arm in HISTORY else 3
    d = np.log(target[:, -h:]/query["reference"])
    if arm in HISTORY:
        return d
    shape = extra[arm] if arm != "static" else np.broadcast_to(query["static_shape"]["landmark"], (len(d), 2))
    return np.column_stack((d, np.log(np.maximum(shape[:, 0], 1e-6)), chart("soft_contact", shape[:, 1])))


def training_records(cfg, bundle):
    out = {"fit": [], "cal": []}
    for row in bundle["rows"]:
        part = "fit" if row["cluster"] in cfg["model_train"] else "cal"
        for name, query in row["queries"].items():
            origins = np.arange(cfg["width"]-1, len(query["target"])-cfg["horizon"], 5) if part=="fit" else np.asarray(row["origins"])
            target, extra = histories(cfg, query, origins)
            y = np.asarray(query["target"])[origins[:,None]+np.arange(1,cfg["horizon"]+1)]
            out[part].append((row, name, query, target, extra, y))
    return out


def controls(cfg, array, row, name, seed):
    """Position-matched innovations with identical target noise across arms."""
    base = q3.paired.seed_for(*row["identity"], name, seed)
    return np.random.default_rng(base).standard_normal((len(array), cfg["draws"], cfg["horizon"], 3))


def physical_path(model, d, extra, row, arm, noise):
    if arm == "persistence":
        return np.broadcast_to(d[:, -1, None, None], noise.shape[:3])[..., None]
    initial = [d[:, -model.lengths[0]:]/row["reference"]]
    if arm in TRIANGLES:
        initial.extend((np.maximum(extra[arm][:, :1], 1e-6), extra[arm][:, 1:2]))
    z = generate_scalar_mixed(model, tuple(initial), noise[..., :len(initial)])
    if arm in TRIANGLES and (np.any(z[..., 1] < 0.) or np.any((z[..., 2] < 0.) | (z[..., 2] > 1.))):
        raise ValueError("T01 generated a triangle outside the physical coordinate chart")
    z[..., 0] *= row["reference"]
    return z


def empirical(paths, y):
    paths = np.asarray(paths)
    if (not np.isfinite(paths).all() or np.any(paths <= 0.)
            or paths.shape[0] != len(y) or paths.shape[-1] != y.shape[-1]):
        raise ValueError("invalid generated T01 distances")
    return np.asarray([crps(v, t).mean() for v,t in zip(paths,y,strict=True)])


def fit():
    cfg, _, _ = registered()
    q3.committed(TRAIN)
    archive = readz(TRAIN)
    if archive["config"] != digest(CONFIG):
        raise ValueError("T01 R1 traces do not match their registration")
    tick = perf_counter()
    sizes = training_records(cfg, archive)
    base = ("distance",)
    kinds = ("distance", "distance", "soft_contact")
    models, probes = {}, {}
    ft, cal = sizes["fit"], sizes["cal"]
    for arm in (*HISTORY, *TRIANGLES):
        traces = []
        for _, _, q, *_ in ft:
            series = np.asarray(q["target"])/q["reference"]
            if arm in TRIANGLES:
                cols = np.asarray(q["triangles"][arm])
                traces.append(np.column_stack((series, np.maximum(cols[:, 0],1e-6), cols[:,1])))
            else:
                traces.append(series[:,None])
        types, lengths = (kinds, (3,1,1)) if arm in TRIANGLES else (base,(int(arm[1:]),))
        models[arm] = fit_pooled_var(traces, types, lengths, ridge=cfg["ridge"])
    for arm in (*HISTORY, *TRIANGLES, "static"):
        sets = [(np.concatenate([features(d,e,q,arm) for _,_,q,d,e,_ in group]),
                 np.concatenate([np.log(y/d[:,-1:]) for _,_,q,d,_,y in group])) for group in (ft, cal)]
        probes[arm] = fit_direct(*sets[0], *sets[1], ridge=cfg["ridge"])
    fit_time = perf_counter()-tick
    ids = [(name, h) for name in METHODS for h in HISTORY[:-1]]
    risks = []
    for row, name, q, d, extra, truth in cal:
        block = []
        for seed in cfg["seeds"]:
            noise = controls(cfg,d,row,name,seed)
            block.append([empirical(physical_path(models[h],d,extra,q,h,noise)[...,0], truth).mean()
                          if mode=="rollout" else empirical(direct_paths(probes[h],features(d,extra,q,h),
                                                 d[:,-1],noise[...,0]),truth).mean() for mode,h in ids])
        risks.append((row["cluster"], np.mean(block,axis=0)))
    table = q3.support.equal_clusters(risks).mean(0)
    scored = {m:{h:float(s) for (route,h),s in zip(ids,table,strict=True) if route==m} for m in METHODS}
    choices = {m:min(h, key=h.get) for m,h in scored.items()}
    q3.seal(FIT, dict(config=digest(CONFIG), models={a: serialization.serialize(v) for a,v in models.items()},
         probes=probes, choices=choices, calibration_risk=scored, model_training_clusters=cfg["model_train"],
         covariance_and_history_clusters=cfg["calibration"], fit_s=fit_time, wall_s=perf_counter()-tick))


def generate(job):
    cfg, fit, row, labels = job
    start = perf_counter()
    models = {a:serialization.recover(serialization.MixedHistoryVAR,m) for a,m in fit["models"].items()}
    output, scores = {}, []
    for name, q in row["queries"].items():
        d = np.asarray(q["target"]).reshape(len(row["origins"]),cfg["width"])
        extra = {a:np.asarray(q["triangles"][a]).reshape(len(d),cfg["width"],2)[:,-1] for a in TRIANGLES}
        item = dict(task=q["task"], support=q["support"], path_hashes={})
        for seed in cfg["seeds"]:
            noise = controls(cfg,d,row,name,seed)
            paths = {}
            for mode, arms in METHODS.items():
                for a in arms:
                    key = f"{mode}/{a}"
                    h = fit["choices"][mode] if a=="target_best" else a
                    if mode == "rollout":
                        full = physical_path(models.get(h),d,extra,q,h,noise)
                        values = full[...,0]
                    else:
                        values = direct_paths(fit["probes"][h],features(d,extra,q,h),d[:, -1],noise[...,0])
                        full = values
                    if not np.isfinite(full).all() or np.any(values <= 0):
                        raise ValueError("nonfinite or nonphysical T01 generation")
                    paths[key] = values
                    item["path_hashes"].setdefault(key,[]).append(sha256(full.tobytes()).hexdigest())
            if labels is not None:
                truth = labels["queries"][name]
                if (labels["origins"] != row["origins"] or q["task"] != truth["task"] or q["reference"] != truth["reference"]):
                    raise ValueError("original T01 task or score window changed")
                y = np.asarray(truth["target"])
                by_arm = {a:empirical(v,y).tolist() for a,v in paths.items()}
                for i,origin in enumerate(row["origins"]):
                    scores.append(dict(identity=row["identity"], cluster=row["cluster"], task=name, origin=origin,
                                       seed=seed, crps={a:s[i] for a,s in by_arm.items()}))
        output[name] = item
    return dict(identity=row["identity"], origins=row["origins"], output=output), scores, perf_counter()-start


def run(workers, scoring=False):
    cfg, _, _ = registered()
    q3.committed(FIT, PREFIX)
    frozen = checked() if scoring else None
    fit, prefix = readz(FIT), readz(PREFIX)
    if any(obj["config"] != digest(CONFIG) for obj in (fit,prefix)):
        raise ValueError("T01 fit or prefix was prepared with another contract")
    labels = [None]*len(prefix["rows"])
    if scoring:
        q3.committed(LABELS)
        truth = readz(LABELS)
        if truth["config"] != digest(CONFIG):
            raise ValueError("T01 labels disagree with the sealed configuration")
        indexed = {tuple(r["identity"]):r for r in truth["rows"]}
        labels = [indexed.pop(tuple(r["identity"])) for r in prefix["rows"]]
        if indexed:
            raise ValueError("some T01 reference trajectories are missing predictions")
    tick = perf_counter()
    rows = q3.support.parallel(generate, ((cfg,fit,r,y) for r,y in zip(prefix["rows"],labels,strict=True)), workers)
    manifest = [a for a,_,_ in rows]
    seconds = sum(s for _,_,s in rows)
    wall = perf_counter()-tick
    if not scoring:
        q3.seal(SEAL, dict(config=digest(CONFIG), fit=digest(FIT), prefix=digest(PREFIX), rows=manifest,
                           wall_s=wall, worker_s=seconds))
        return
    if manifest != frozen["rows"]:
        raise ValueError("generated T01 paths did not match the pre-label hashes")
    scores = [s for _,r,_ in rows for s in r]
    if len(scores) != 3108*len(cfg["seeds"]):
        raise ValueError("T01 scoring did not preserve all registered windows and seeds")
    return scores, wall, seconds


def checked():
    q3.committed(SEAL,FIT,PREFIX)
    archived = readz(SEAL)
    if (archived["config"], archived["fit"], archived["prefix"]) != tuple(digest(p) for p in (CONFIG,FIT,PREFIX)):
        raise ValueError("T01 forecast was modified prior to scoring")
    return archived


def summarize(cfg, records):
    out = {}
    for track, clusters in cfg["track_clusters"].items():
        here = [r for r in records if r["identity"][0]==track]
        out[track] = {}
        for mode, arms in METHODS.items():
            data = q3.support.equal_clusters((r["cluster"], [r["crps"][f"{mode}/{a}"] for a in arms]) for r in here)
            means = data.mean(0)
            sample = np.random.default_rng(cfg["bootstrap_seed"]).integers(clusters, size=(cfg["bootstrap_draws"], clusters))
            if len(data) != clusters or len(here) != clusters*28*len(cfg["seeds"]):
                raise ValueError("T01 score changed track coverage")
            contrasts = {}
            for j,a in enumerate(arms):
                if a=="landmark":
                    continue
                delta = data[:,0]-data[:,j]
                contrasts[a] = dict(delta=float(delta.mean()), ci95=np.quantile(delta[sample].mean(1),[.025,.975]).tolist(),
                                     relative_improvement=float(1.-means[0]/means[j]))
            out[track][mode] = dict(clusters=clusters, windows=len(here)//len(cfg["seeds"]),
                means=dict(zip(arms,means,strict=True)), paired=contrasts)
    return out


def score(workers):
    cfg, _, _ = registered()
    rows, wall, worker = run(workers, scoring=True)
    q3.seal(SCORES, rows)
    stats = summarize(cfg, rows)
    gate = {t: all(p[a]["relative_improvement"] >= cfg["effect"] and p[a]["ci95"][1] < 0
                   for a in ("H5","target_best")) and p["swap"]["ci95"][1] < 0
            for t, versions in stats.items() for p in [versions["rollout"]["paired"]]}
    write(SUMMARY, dict(tracks=stats, rollout_gate=gate, raw=digest(SCORES), labels=digest(LABELS), forecast=digest(SEAL),
                        score_s=wall, score_worker_s=worker))


def verify(workers):
    cfg, _, _ = registered()
    q3.committed(SCORES,SUMMARY)
    rows, _, _ = run(workers, scoring=True)
    if rows != readz(SCORES) or summarize(cfg, rows) != native.read(SUMMARY)["tracks"]:
        raise ValueError("T01 landmark raw scores or intervals did not replay")
    seal = checked()
    exact = sum(len(v) for r in seal["rows"] for q in r["output"].values() for v in q["path_hashes"].values())
    write(AUDIT, dict(exact=True, windows=3108, trajectories=len(seal["rows"]), hashes=exact, window_seed_scores=len(rows)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze","train","prefix","fit","forecast","labels","score","verify"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.stage in ("train","prefix","labels"):
        collect(args.stage,args.workers)
    elif args.stage in ("forecast","score","verify"):
        {"forecast":run,"score":score,"verify":verify}[args.stage](args.workers)
    else:
        {"freeze":freeze,"fit":fit}[args.stage]()
