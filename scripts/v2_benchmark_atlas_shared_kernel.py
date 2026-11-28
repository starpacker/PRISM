"""Test whether a single finite-memory transition transfers across three physical readouts."""
from argparse import ArgumentParser
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import tomllib
import traceback

import numpy as np

from prism import data
from prism.v2 import atlas
from prism.v2.labels import label_future
from prism.v2.multistep_memory import refine_streaming
from prism.v2.operators import execute
from prism.v2.streaming_memory import StreamingMemory
from prism.v2.taskspec import parse_task
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_multitask as joint
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_replay_atlas_context import restore_model
from scripts.v2_replay_benchmark import task_for


BASE = Path("results/benchmark")
REFERENCE = BASE / "atlas_multitask_physical_torsion_v2"
REGISTRY = BASE / "atlas_multitask_protocol_v1"
PHYSICAL_OPERATORS = "1ff802bf03d504f178300fa033d6b3699092c2521beaaa6997897c92b67ba533"
FAMILIES = ("T02", "T04", "T11")
ARMS = ("shared_one", "shared_multi", "separate_one", "separate_multi")


def rollout(memory, observed, noise, location, scale):
    """Advance each encoded channel with exactly the same scalar recurrence."""
    observed, noise = np.asarray(observed), np.asarray(noise)
    location, scale = np.asarray(location), np.asarray(scale)
    if (observed.ndim != 3 or noise.ndim != 4 or len(observed) != len(noise)
            or observed.shape[1] != memory.observed_frames or location.shape != observed.shape[2:]
            or scale.shape != location.shape or noise.shape[-1] != len(scale)
            or np.any(scale <= 0) or not np.isfinite(scale).all()):
        raise ValueError("shared transition requires aligned standardized tokens and the declared prefix")
    batch, samples, steps, dimension = noise.shape
    normalized = (observed - location) / scale
    history = normalized.transpose(0, 2, 1).reshape(batch*dimension, memory.observed_frames, 1)
    streams = noise.transpose(0, 3, 1, 2).reshape(batch*dimension, samples, steps, 1)
    paths = memory.generate_batch(history, streams)
    return paths.reshape(batch, dimension, samples, steps).transpose(0, 2, 3, 1)*scale + location


def descriptors(case, protocol, n_ca):
    for query in case["queries"]:
        yield query["family"], query["kind"], parse_task(query["task"]), 1.0
    task = task_for(protocol, 0, n_ca, 300)
    yield "T11", "gyration", task, task.prediction.threshold


def geometry(root, case):
    pdb = root / case["pdb"]
    if coverage._digest(pdb) != case["pdb_sha256"] or coverage._tag(root / case["xtc"]) != case["xtc_stat"]:
        raise ValueError("changed training or evaluation trajectory")
    rep = data.inspect_atlas(pdb, case["replica"])
    if rep.path != root / case["xtc"] or sha256(rep.sequence.encode()).hexdigest() != case["seq_hash"]:
        raise ValueError("changed registered trajectory identity")
    stride = round(.1 / rep.dt_ns)
    if not np.isclose(stride * rep.dt_ns, .1, rtol=0, atol=1e-9):
        raise ValueError("registered times cannot be read from this trajectory")
    return rep, stride


def projections(root, case, protocol):
    rep, stride = geometry(root, case)
    trajectory = atlas.build_structure(rep, np.arange(0, rep.n_frames, stride))
    n_ca = int(np.count_nonzero(trajectory.atom_name == "CA"))
    traces = {}
    for family, kind, task, physical_scale in descriptors(case, protocol, n_ca):
        if task.observable not in traces:
            traces[task.observable] = execute(task.observable, trajectory)
        yield family, kind, task, physical_scale, traces[task.observable]
    if coverage._tag(rep.path) != case["xtc_stat"]:
        raise ValueError("source changed during readout")


def balanced_windows(root, cases, protocol):
    # One scalar trajectory per start, protein and family. Rotate over physical
    # tasks/channels deterministically; neither outcomes nor risk flags enter.
    width, horizon = 21, 50
    rows = defaultdict(list)
    moments = defaultdict(list)
    source_counts = []
    for case, _ in cases:
        if case["track"] != "train" or case["replica"] != 1:
            raise ValueError("only registered training R1 may fit the kernel")
        traces = defaultdict(list)
        for family, kind, task, physical_scale, series in projections(root, case, protocol):
            if kind == "break":
                continue
            encoded = controls.encode(family, series / physical_scale)
            moments[family].append(encoded)
            for channel in range(encoded.shape[1]):
                traces[family].append((task.id, channel, encoded[:, channel]))
        counts = {}
        for family, entries in traces.items():
            entries.sort(key=lambda e:e[:2])
            n = len(entries[0][2])
            starts = np.arange(0, n-width-horizon+1, controls.FIT_HOP)
            offset = int.from_bytes(sha256(f"{case['system']}|{family}".encode()).digest()[:4], "little")
            indices = (np.arange(len(starts)) + offset) % len(entries)
            for i, (_, channel, series) in enumerate(entries):
                chosen = starts[indices == i]
                indices_t = chosen[:, None] + np.arange(width+horizon)
                rows[family].append((channel, series[indices_t]))
            counts[family] = len(starts)
        if set(counts) != set(FAMILIES) or len(set(counts.values())) != 1:
            raise ValueError("unbalanced family estimates for a training protein")
        source_counts.append(dict(system=case["system"], cluster=case["cluster"], windows_by_family=counts))
    pairs, norms = {}, {}
    for family in FAMILIES:
        values = np.concatenate(moments[family])
        location, scale = values.mean(axis=0), values.std(axis=0)
        if np.any(scale <= 1e-10):
            raise ValueError("a training channel has effectively zero variance")
        normalized = np.concatenate([(array-location[ch])/scale[ch] for ch,array in rows[family]])
        pairs[family] = normalized[:, :width, None], normalized[:, width:, None]
        norms[family] = dict(location=location.tolist(), scale=scale.tolist())
    return pairs, norms, source_counts


def fit_kernels(root, cases, protocol):
    pairs, norms, source_counts = balanced_windows(root, cases, protocol)
    pairs["shared"] = tuple(np.concatenate([pairs[f][i] for f in FAMILIES]) for i in (0,1))
    params = {}
    for family, (x,y) in pairs.items():
        one = StreamingMemory.fit(x, y[:, :1], half_life_ns=trial.HALF_LIFE_NS, stride_ns=.1, ridge=controls.RIDGE)
        multi, diag = refine_streaming(one, x, y, leads=trial.CONTACT_REFINE_LEADS, maxiter=trial.CONTACT_REFINE_MAXITER)
        for label, model in (("one",one), ("multi",multi)):
            transition = model.transition
            state = dict(observed_frames=model.observed_frames, decay=model.decay,
                         **{name:getattr(transition,name).tolist() for name in ("mean","scale","coef","noise")})
            params[f"{family}/{label}"] = dict(state=state, windows=len(x), diagnostics=diag if label=="multi" else {})
    return dict(parameters=params, normalizations=norms, training=source_counts)


def forecast(models, norms, task, family, prefix, physical_scale, identities, protocol, *, routes=None):
    """This boundary receives normalized-coordinate inputs from the observed frames only."""
    encoded = controls.encode(family, prefix/physical_scale)
    seeds, blocks = joint.seeds_and_blocks(family, protocol)
    width = encoded.shape[-1]
    if encoded.shape[1] != task.protocol.history_frames:
        raise ValueError("unregistered initial history")
    scores = defaultdict(list)
    keys = trial.forecast_seed_keys(identities)
    if routes is None:
        routes = {}
        for arm in ARMS:
            scope, fit = arm.split("_")
            group = "shared" if scope == "shared" else family
            routes[arm] = f"{group}/{fit}"
    for seed in seeds:
        # Use the same stream as the reference with one unused auxiliary column.
        noise = trial.forecast_innovations(keys,seed,task.horizon_frames,width+1,blocks)[...,:width]
        for arm, key in routes.items():
            params = norms[family]
            sampled = rollout(models[key], encoded, noise, params["location"], params["scale"])
            scores[arm].append(controls.decode(family, sampled)*physical_scale)
    return scores


def score_batch(meta, task, family, origins, paths, labels, source, output):
    for i, origin in enumerate(origins):
        key = (*controls._case_key(meta), task.id, origin)
        record = source[key]
        output[key] = dict(archive=record, seeded={}, path_digests={})
    for arm, seeds in paths.items():
        for paths_one in seeds:
            values = trial.score_ensembles(task, family, paths_one[:,None], labels)[:,0]
            for i, origin in enumerate(origins):
                row = output[(*controls._case_key(meta), task.id, origin)]
                row["seeded"].setdefault(arm,[]).append(float(values[i]))
                row["path_digests"].setdefault(arm,[]).append(sha256(np.ascontiguousarray(paths_one[i]).tobytes()).hexdigest())


def evaluate(root, cases, protocol, state, source, *, family_routes=None):
    models = {key:restore_model(s["state"], controls.RIDGE) for key,s in state["parameters"].items()}
    norms = state["normalizations"]
    output = {}
    for case, registry in cases:
        schedule = defaultdict(list)
        for origin in registry["risk"]:
            if origin["tasks"]:
                for name in origin["tasks"].values():
                    schedule[name].append(origin["origin"])
        for family, _, task, scale, trace in projections(root, case, protocol):
            origins = schedule.pop(task.id, [])
            if not origins:
                continue
            indices = np.array(origins)[:,None] + np.arange(1-task.protocol.history_frames, 1)
            identities = [(*controls._case_key(case), task.id, origin) for origin in origins]
            paths = forecast(models, norms, task, family, trace[indices], scale, identities, protocol,
                             routes=family_routes[family] if family_routes else None)
            labels = [label_future(task,trace,origin) for origin in origins]
            score_batch(case,task,family,origins,paths,labels,source,output)
        if schedule:
            raise ValueError("missing scheduled query")
    if output.keys() != source.keys():
        raise ValueError("different source/score denominators")
    result = []
    for entry in output.values():
        old = entry["archive"]
        retained = ("persistence", "train_climatology", "target_stream", "target_history_var", "rolling_memory", "hgb_ema_rms3")
        identity = {k:old[k] for k in (*joint.KEYS, "query", "family", "kind", "origin", "event_lead") if k in old}
        scores = {k:v for k,v in old["scores"].items() if k in retained}
        scores.update({arm:float(np.mean(seeds)) for arm,seeds in entry["seeded"].items()})
        result.append(dict(identity, scores=scores, seeded=entry["seeded"], path_digests=entry["path_digests"]))
    return result


def replay(root, cases, protocol, state, rows, *, family_routes=None):
    models = {key:restore_model(s["state"], controls.RIDGE) for key,s in state["parameters"].items()}
    by_case = {controls._case_key(c):c for c,_ in cases}
    seen = set()
    matched = []
    for row in rows:
        key = row["track"], row["family"]
        if key in seen:
            continue
        seen.add(key)
        case = by_case[controls._case_key(row)]
        rep, stride = geometry(root, case)
        origin = row["origin"]
        observed = atlas.build_structure(rep, (np.arange(-20,1)+origin)*stride)
        ca = int(np.count_nonzero(observed.atom_name == "CA"))
        family, _, task, scale = next(t for t in descriptors(case,protocol,ca) if t[2].id == row["query"])
        prefix = execute(task.observable, observed)
        paths = forecast(models, state["normalizations"], task, family, prefix[None], scale, [controls._window_key(row)], protocol,
                         routes=family_routes[family] if family_routes else None)
        truth = atlas.build_structure(rep, (np.arange(1,51)+origin)*stride)
        values = np.r_[prefix[-1], execute(task.observable,truth)]
        label = label_future(task,values,0)
        for arm,seeds in paths.items():
            for i,p in enumerate(seeds):
                digest = sha256(np.ascontiguousarray(p[0]).tobytes()).hexdigest()
                score = trial.score_ensembles(task,family,p[:,None],[label]).item()
                if digest != row["path_digests"][arm][i] or abs(score-row["seeded"][arm][i])>1e-12:
                    raise ValueError("independent single-prefix path or score replay differs")
        matched.append(dict(track=key[0], family=family, query=task.id, system=row["system"], origin=origin,
                            exact_path_hashes=sum(map(len,paths.values()))))
    if len(seen) != 9:
        raise ValueError("replay requires all nine family and role cells")
    return matched


def summarize(rows):
    summary = controls.summarize(rows)
    rng = np.random.default_rng(controls.BOOTSTRAP_SEED)
    contrasts = {}
    for role, results in summary.items():
        contrasts[role] = {}
        for family in FAMILIES:
            values = results[family]
            n = values["shared_multi"]["clusters"]
            indices = rng.integers(0, n, (5000, n))
            compared = {}
            for a,b in (("shared_multi","separate_multi"), ("shared_one","separate_one"),
                        ("shared_multi","shared_one"), ("shared_multi","target_stream"),
                        ("shared_multi","target_history_var"), ("separate_multi","separate_one")):
                diff = np.subtract(values[a]["cluster_scores"], values[b]["cluster_scores"])
                compared[a+"-"+b] = dict(mean=float(diff.mean()),
                                         ci95=np.quantile(diff[indices].mean(axis=1), [.025,.975]).tolist())
            contrasts[role][family] = compared
    return summary, contrasts


def sources():
    paths = dict(cohort=controls.FROZEN_CONFIG, r3=BASE/"projector_atlas_r3_v1.config.json",
                 registry=REGISTRY.with_suffix(".config.json"), windows=REGISTRY.with_suffix(".coverage.json"),
                 reference=REFERENCE.with_suffix(".raw.json.gz"), summary=REFERENCE.with_suffix(".summary.json"),
                 lineage=REFERENCE.with_suffix(".lineage.json"), operators=Path("prism/v2/operators.py"))
    hashes = {k:coverage._digest(p) for k,p in paths.items()}
    if (hashes["operators"] != PHYSICAL_OPERATORS or hashes["cohort"] != controls.FROZEN_CONFIG_HASH
            or hashes["reference"] != "78a82fb9dd8b94735451c4b084876fb9c4ab65591884d44e33cefc635a9d740b"):
        raise ValueError("shared-kernel fit needs corrected physical geometry and the verified common-window scores")
    files = {name:json.loads(path.read_bytes()) for name,path in paths.items() if name not in {"reference","operators"}}
    if (files["summary"]["raw_sha256"] != hashes["reference"] or files["summary"]["failures"]
            or files["windows"]["config_sha256"] != hashes["registry"]
            or files["lineage"]["physical_operator_sha256"] != hashes["operators"]):
        raise ValueError("reference physical cohort or comparison is inconsistent")
    catalogue = {controls._case_key(c):c for c in files["cohort"]["cases"]+files["r3"]["cases"]}
    cases = []
    for original,row in zip(files["registry"]["cases"],files["windows"]["rows"],strict=True):
        c = catalogue[controls._case_key(original)]
        if controls._case_key(c) != controls._case_key(row["record"]) or any(c[k]!=v for k,v in original.items()):
            raise ValueError("trajectory or canonical group changed")
        cases.append((c,row))
    with gzip.open(paths["reference"],"rt") as f:
        data_rows = json.load(f)["rows"]
    reference = {controls._window_key(r):r for r in data_rows}
    if len(reference)!=len(data_rows):
        raise ValueError("duplicate corrected reference windows")
    return cases,files["registry"]["t11_protocol"],reference,{str(paths[k]):v for k,v in hashes.items()}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dest = args.out
    dest.mkdir(exist_ok=False,parents=True)
    cases, protocol, reference, parents = sources()
    training = [(c,r) for c,r in cases if c["track"] == "train"]
    evaluation = [(c,r) for c,r in cases if c["track"] != "train"]
    if len(training)!=30 or any(c["track"] not in {"validation_protein","validation_replica","validation_replica_3"}
                                for c,_ in evaluation):
        raise ValueError("expected the unchanged development and training roles")
    config = dict(schema="prism-shared-physical-kernel-v1", parents=parents, arms=ARMS,
        training=[c["cluster"] for c,_ in training], training_hop=controls.FIT_HOP, memory_half_life_ns=trial.HALF_LIFE_NS,
        design="same scalar affine Gaussian kernel for every standardized encoded coordinate, independent noises; "
               "three physical operator families have R1-only channel means and scales, with no task ID in recurrence",
        ablation="one-step vs analytic multistep marginal CRPS, one pooled kernel vs three single-family kernels",
        sampling="same number of scalar windows from each family in each R1 trajectory at five-frame hop; deterministic "
                 "cycle over the distinct available physical observables and their sine/cosine or log channels",
        leads=trial.CONTACT_REFINE_LEADS, maxiter=trial.CONTACT_REFINE_MAXITER, ridge=controls.RIDGE,
        roles={f:dict(seeds=joint.seeds_and_blocks(f,protocol)[0],
                      samples=trial.SAMPLES*joint.seeds_and_blocks(f,protocol)[1]) for f in FAMILIES},
        code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        code_sha256=coverage._digest(Path(__file__)), bootstrap_seed=controls.BOOTSTRAP_SEED,
        training_metric="Gaussian marginal CRPS in standardized coordinates; official task metrics unchanged at scoring")
    coverage._write(dest/"config.json",config)
    start = time.perf_counter()
    try:
        root = Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
        state = fit_kernels(root,training,protocol)
        state["fit_s"] = time.perf_counter()-start
        state["config_sha256"] = coverage._digest(dest/"config.json")
        coverage._write(dest/"fit.json",state)
        state = json.loads((dest/"fit.json").read_bytes())
        tick = time.perf_counter()
        rows = evaluate(root,evaluation,protocol,state,reference)
        eval_s = time.perf_counter()-tick
        raw = dest/"raw.json.gz"
        with raw.open("xb") as stream, gzip.GzipFile(fileobj=stream, mode="wb",mtime=0) as compressed:
            compressed.write(json.dumps(rows,allow_nan=False,separators=(",",":")).encode())
        matched = replay(root,evaluation,protocol,state,rows)
        coverage._write(dest/"replay.json",dict(results=matched,raw_sha256=coverage._digest(raw),failures=[]))
        scores,contrasts = summarize(rows)
        coverage._write(dest/"summary.json",dict(raw_sha256=coverage._digest(raw), fit_sha256=coverage._digest(dest/"fit.json"),
                        replay_sha256=coverage._digest(dest/"replay.json"), failures=[],scores=scores,paired=contrasts,
                        windows=len(rows), fit_s=state["fit_s"], eval_s=eval_s, wall_s=time.perf_counter()-start))
    except Exception:
        coverage._write(dest/"failure.json",dict(error=traceback.format_exc(), elapsed_s=time.perf_counter()-start))
        raise
    print(dest/"summary.json",coverage._digest(dest/"summary.json"),flush=True)


if __name__ == "__main__":
    main()
