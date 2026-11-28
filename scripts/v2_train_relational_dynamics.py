"""Freeze and train one interacting, query-independent physical transition on canonical ATLAS R1."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib
import traceback

import mdtraj as md
import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize

from prism.v2 import atlas
from prism.v2.context_projector import candidate_indices, propose_context
from prism.v2.operators import execute
from prism.v2.query_projector import project_query
from prism.v2.relational_dynamics import (FEATURE_COUNT, KINDS, LOG_VARIANCE_BOUNDS,
    MODEL_STRIDE_NS, PARAMETERS, RelationalDynamics, chart, generate_paths, load_model,
    local_features, set_features, wrap)
from prism.v2.taskspec import parse_task
from scripts import v2_benchmark_atlas_shared_kernel as base
from scripts import v2_benchmark_task_coverage as coverage
from scripts.v2_replay_t03_taskspec import dsl as sidechain_dsl

DEST = Path("results/benchmark/atlas_relational_dynamics_v1")
CORE = Path("results/benchmark/atlas_cluster_scaling_v1/config.json")
SIDE = Path("results/benchmark/atlas_t03_rotamer_v1/config.json")
PROTOCOL = Path("results/benchmark/atlas_multitask_protocol_v1.config.json")
CANONICAL = Path("data/splits/global_canonical.json")
SEEDS = (20261231, 20270101, 20270102)
FAMILIES = ("T02", "T03", "T04", "T11")
HISTORY = (1,2,3,4,8,21)
SET_BATCHES = 16
STARTS = 16
SCHEMA = "prism-relational-physical-state-v1"
SOURCES = (CORE, SIDE, PROTOCOL, CANONICAL, Path(__file__), Path("prism/v2/relational_dynamics.py"),
    Path("prism/v2/operators.py"), Path("prism/v2/query_projector.py"), Path("prism/v2/context_projector.py"),
    Path("prism/v2/atlas.py"), Path("prism/data.py"), Path(base.__file__),
    Path("scripts/v2_replay_t03_taskspec.py"), Path("scripts/v2_replay_benchmark.py"))


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def training_registration():
    core, side = read(CORE), read(SIDE)
    allowed = set(core["levels"]["30"])
    forks = read(PROTOCOL)["training_cluster_folds"]
    native = {r["system"]:r for r in read(CANONICAL)["systems"] if r["dataset"] == "ATLAS"}
    side_cases = {r["system"]:r for r in side["cases"] if r["track"] == "train"}
    cases = []
    for c in core["cases"]:
        if c["cluster"] not in allowed:
            continue
        s, n = side_cases[c["system"]], native[c["system"]]
        keys = ("cluster","system","replica","track","seq_hash","pdb_sha256","xtc","xtc_stat")
        if (c["replica"] != 1 or c["track"] != "train" or n["split"] != "train" or
                n["cluster"] != c["cluster"] or n["seq_hash"] != c["seq_hash"] or any(c[k] != s[k] for k in keys)):
            raise ValueError("R1 system, source or canonical group mismatch")
        cases.append(dict(c, sidechains=s["queries"], fold=forks[c["cluster"]]))
    if len(cases) != 30 or {r["cluster"] for r in cases} != set(forks) or set(forks) != allowed:
        raise ValueError("training requires the registered 30 canonical R1 clusters")
    return sorted(cases,key=lambda c:c["cluster"])


def freeze():
    DEST.mkdir(parents=True, exist_ok=True)
    path = DEST/"config.json"
    if path.exists():
        raise FileExistsError(path)
    cases = training_registration()
    save(path, dict(schema=SCHEMA, stride_ns=MODEL_STRIDE_NS, kinds=KINDS, train_seeds=SEEDS, cases=cases,
        sources={str(p):digest(p) for p in SOURCES}, code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        sampling=dict(families=FAMILIES, per_cluster_per_family_sets=SET_BATCHES, origins_per_set=STARTS,
            target="uniform occurrence over each family's frozen nonduplicate spatial queries",
            selection="per seeded set choose 0,1,2,3 auxiliaries round robin, draw distinct executable nodes from local typed and chainwide pools, independent H per variable",
            H=HISTORY, R1_origin="sample without replacement per set from grid origin 20 then every five frames with one following transition",
            weights="equal mapping windows per cluster and family; each map receives weight one across its K transition losses"),
        estimator="shared drift and log variance plus typed deviations; seven finite-history features and three mean messages per sender type. All tokens update simultaneously using independent normal noise on the physical chart.",
        training="fixed one-step conditional likelihood baseline, drift weighted ridge and log variance penalized Gaussian NLL. No lead/event loss, development-based selection or model-specific test strata.",
        fit=dict(global_penalty=.0002, typed_penalty=.001, global_intercept=1e-8, typed_intercept=.0001,
                 optimizer="L-BFGS-B log variance maxiter 140; drift direct joint ridge", log_variance_bounds=LOG_VARIANCE_BOUNDS),
        budget="sum of retained H_i scalar chart coordinates per generated path, no recurrent hidden state. Input geometry, weights, transient feature tensors, RNG and stored output separate.",
        stability="generated log lengths restricted to static log length +/-10; bounded-angle/contact logit restricted to +/-16, torsions wrapped into [-pi,pi)",
        reporting="independent native R1 replay and all three model checksums; official development model comparisons external and all confirmation sealed"))


def extract(args):
    root, case, protocol = args
    if case["track"] != "train" or case["replica"] != 1:
        raise ValueError("refusing non-training trajectory for model fitting")
    tick = perf_counter()
    rep,stride = base.geometry(root,case)
    source_sha = digest(rep.path)
    structure = atlas.build_structure(rep, np.arange(0,rep.n_frames,stride))
    static = replace(structure, xyz_nm=md.load_pdb(str(root/case["pdb"])).xyz.astype(float))
    n_ca = np.count_nonzero(static.atom_name == "CA")
    targets = [(f,task) for f,kind,task,_ in base.descriptors(case,protocol,n_ca) if kind != "break"]
    targets.extend(("T03",parse_task(sidechain_dsl(q))) for q in case["sidechains"])
    nodes, layout, variables = {}, [], []
    columns = []

    def column(node, name):
        if node not in nodes:
            idx = len(nodes)
            nodes[node] = idx
            trace = execute(node,structure)
            ref = float(execute(node,static)[0])
            chart(node.op,trace)
            chart(node.op,ref)
            columns.append(trace)
            variables.append(dict(index=idx, name=name, kind=node.op, unit=node.unit, reference=ref,
                                  program_repr=repr(node), trace_sha256=hashlib.sha256(trace.tobytes()).hexdigest()))
        return nodes[node]

    for f, task in targets:
        bound = project_query(task,static)
        qid = column(task.observable,task.id)
        pool = propose_context(static,bound,expanded=True)
        eligible = sorted({column(pool[i].node,pool[i].name) for i in candidate_indices(pool,"typed")})
        layout.append(dict(family=f,id=task.id,target=qid,auxiliaries=[i for i in eligible if i!=qid],
                           target_atoms=list(bound.atom_indices),binding=bound.binding_hash))
    global_ids = next(r["auxiliaries"] for r in layout if r["family"]=="T11")
    for row in layout:
        row["auxiliaries"] = sorted((set(row["auxiliaries"]) | set(global_ids)) - {row["target"]})
    if coverage._tag(rep.path) != case["xtc_stat"] or digest(root/case["pdb"]) != case["pdb_sha256"]:
        raise ValueError("registered geometry changed during extraction")
    return dict(system=case["system"],cluster=case["cluster"],xtc_sha256=source_sha,grid_frames=structure.n_frames,
                stride_native=stride,source_dt_ns=rep.dt_ns,variables=variables,queries=layout,seconds=perf_counter()-tick),np.stack(columns)


def prepare(cfg, workers):
    tick = perf_counter()
    root = Path(tomllib.loads(Path("configs/local.toml").read_text())["paths"]["atlas"])
    protocol = read(PROTOCOL)["t11_protocol"]
    path = DEST/"r1_traces.npz"
    if path.exists() or (DEST/"training_sources.json").exists():
        raise FileExistsError("registered training trace archive exists")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        items = list(pool.map(extract,[(root,c,protocol) for c in cfg["cases"]]))
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream,**{layout["system"]:values for layout,values in items})
    path.with_suffix(".tmp").replace(path)
    save(DEST/"training_sources.json",dict(config_sha256=digest(DEST/"config.json"),cases=[s for s,_ in items],
         data_sha256=digest(path),wall_s=perf_counter()-tick, workers=workers,failures=[]))
    print("physical training sources",len(items),flush=True)


def training_examples(layouts, arrays, seed):
    rng = np.random.default_rng(seed)
    x, tags, y, weights = [], [], [], []
    records, shapes = [], Counter()
    for case in layouts:
        variables = case["variables"]
        raw = arrays[case["system"]]
        values = [chart(v["kind"],row) for row,v in zip(raw,variables,strict=True)]
        refs = [chart(v["kind"],v["reference"]) for v in variables]
        by_family = {f:[q for q in case["queries"] if q["family"]==f] for f in FAMILIES}
        valid = np.arange(20,case["grid_frames"]-1,5)
        for family in FAMILIES:
            queries = by_family[family]
            for j in range(SET_BATCHES):
                q = queries[rng.integers(len(queries))]
                k = min(j % 4,len(q["auxiliaries"]))
                ids = [q["target"],*sorted(int(i) for i in rng.choice(q["auxiliaries"],size=k,replace=False))]
                histories = rng.choice(HISTORY,size=len(ids))
                t = np.sort(rng.choice(valid,size=STARTS,replace=False))
                kinds = tuple(variables[i]["kind"] for i in ids)
                own = [local_features(typ,values[i][t[:,None]-np.arange(h-1,-1,-1)],refs[i])
                       for i,h,typ in zip(ids,histories,kinds,strict=True)]
                features = set_features(kinds,own)
                for i,typ,feat in zip(ids,kinds,features,strict=True):
                    delta = values[i][t+1] - values[i][t]
                    x.append(feat)
                    tags.append(np.repeat(KINDS.index(typ),len(t)))
                    y.append(wrap(delta) if typ=="torsion" else delta)
                    weights.append(np.full(len(t),1./len(ids)))
                shapes[len(ids)] += len(t)
                records.append(dict(cluster=case["cluster"],family=family,query=q["id"],tokens=ids,
                                    histories=histories.tolist(),origins=t.tolist()))
    return tuple(np.concatenate(v) for v in (x,tags,y,weights)),records,dict(shapes)


def fit_parameters(x, kinds, y, weights):
    rows, dims = x.shape
    if dims != FEATURE_COUNT or rows != len(kinds) or len(y) != rows or len(weights) != rows:
        raise ValueError("misaligned physical transition table")
    n = len(KINDS)
    design = np.zeros((rows,(n+1)*dims))
    design[:,:dims] = x
    for j in range(n):
        mask = kinds == j
        design[mask,(j+1)*dims:(j+2)*dims] = x[mask]
    w = weights/weights.sum()
    penalty = np.tile(np.full(dims,.001),n+1)
    penalty[:dims] = .0002
    penalty[::dims] = .0001
    penalty[0] = 1e-8
    gram = design.T @ (w[:,None]*design)
    drift = solve(gram+np.diag(penalty), design.T@(w*y),assume_a="pos")
    residual2 = np.square(y-design@drift)

    def likelihood(a):
        pred = design @ a
        lv = np.clip(pred,*LOG_VARIANCE_BOUNDS)
        ratio = residual2*np.exp(-lv)
        diff = .5*w*(1.-ratio) * ((pred>=LOG_VARIANCE_BOUNDS[0]) & (pred<=LOG_VARIANCE_BOUNDS[1]))
        return .5*np.sum(w*(lv+ratio)) + .5*np.dot(penalty,a*a), design.T@diff+penalty*a

    start = np.zeros_like(drift)
    for j in range(n):
        mask = kinds == j
        start[(j+1)*dims] = np.log(max(np.average(residual2[mask],weights=w[mask]),1e-8))
    opt = minimize(likelihood,start,method="L-BFGS-B",jac=True,options=dict(maxiter=140,ftol=1e-10))
    if not np.isfinite(opt.x).all() or not np.isfinite(opt.fun):
        raise ValueError("nonfinite physical parameter fit")
    variances = opt.x.reshape(n+1,dims)
    drift = drift.reshape(n+1,dims)
    model = RelationalDynamics(drift[0],drift[1:],variances[0],variances[1:])
    return model,dict(n_rows=rows,weight=float(weights.sum()),optimizer_success=bool(opt.success),
        optimizer_message=str(opt.message),iterations=opt.nit,final_gaussian_nll=float(opt.fun-.5*np.dot(penalty,opt.x*opt.x)),
        rows_by_operator={k:int(np.sum(kinds==j)) for j,k in enumerate(KINDS)})


def train(cfg, seed):
    import gzip
    tick = perf_counter()
    source = read(DEST/"training_sources.json")
    data = DEST/"r1_traces.npz"
    if (source["config_sha256"] != digest(DEST/"config.json") or
            source["data_sha256"] != digest(data) or seed not in cfg["train_seeds"]):
        raise ValueError("unexpected data archive, source manifest or training seed")
    out = DEST/f"seed_{seed}.json"
    if out.exists():
        raise FileExistsError(out)
    with np.load(data) as arrays:
        dataset, ids, sizes = training_examples(source["cases"],arrays,seed)
    features_s = perf_counter()-tick
    tick = perf_counter()
    model,stat = fit_parameters(*dataset)
    fit_s = perf_counter()-tick
    ids_path = DEST/f"windows_{seed}.json.gz"
    with gzip.GzipFile(str(ids_path.with_suffix(".tmp")),"wb",mtime=0) as stream:
        stream.write(json.dumps(ids,separators=(",",":")).encode())
    ids_path.with_suffix(".tmp").replace(ids_path)
    save(out,dict(schema=SCHEMA, kinds=KINDS, stride_ns=MODEL_STRIDE_NS, train_seed=seed,
        source_sha256=digest(DEST/"training_sources.json"), config_sha256=digest(DEST/"config.json"),
        windows_sha256=digest(ids_path), train_sources=30,training_sets=len(ids),mapping_windows_by_K=sizes,
        feature_s=features_s, fit_s=fit_s, fit=stat,parameters={p:getattr(model,p).tolist() for p in PARAMETERS}))
    print("trained",seed,stat["n_rows"],"tokens",fit_s,"fit seconds",flush=True)


def replay(cfg):
    source = read(DEST/"training_sources.json")
    root = Path(tomllib.loads(Path("configs/local.toml").read_text())["paths"]["atlas"])
    protocol = read(PROTOCOL)["t11_protocol"]
    records = []
    start = perf_counter()
    with np.load(DEST/"r1_traces.npz") as arrays:
        for idx in (0,14,29):
            native,physical = extract((root,cfg["cases"][idx],protocol))
            case = source["cases"][idx]
            if (any(native[k]!=case[k] for k in native if k!="seconds") or
                    not np.array_equal(arrays[case["system"]],physical)):
                raise ValueError("independent re-extraction altered physical operators or traces")
            for family in FAMILIES:
                q = next(t for t in case["queries"] if t["family"]==family)
                ids = [q["target"],*q["auxiliaries"][:2]]
                anchors = [case["variables"][i]["reference"] for i in ids]
                kinds = [case["variables"][i]["kind"] for i in ids]
                lengths = [3,1,2][:len(ids)]
                origins = np.array([27,77])
                offsets = [origins[:,None]-np.arange(h-1,-1,-1) for h in lengths]
                a = [physical[i][which] for i,which in zip(ids,offsets,strict=True)]
                b = [arrays[case["system"]][i][which] for i,which in zip(ids,offsets,strict=True)]
                z = np.random.default_rng(97).normal(size=(2,8,50,len(ids)))
                for seed in SEEDS:
                    model = load_model(DEST/f"seed_{seed}.json")
                    tick = perf_counter()
                    y = generate_paths(model,kinds,a,anchors,innovations=z)
                    seconds = perf_counter()-tick
                    other = generate_paths(model,kinds,b,anchors,innovations=z)
                    changed = [t.copy() for t in a]
                    # The counterfactual perturbs only the first auxiliary's allowed initial value.
                    k = kinds[1]
                    if k in ("distance","gyration"):
                        changed[1][:,-1] *= 1.15
                    elif k == "angle":
                        changed[1][:,-1] = .8*changed[1][:,-1]+.1*np.pi
                    elif k == "soft_contact":
                        changed[1][:,-1] = .8*changed[1][:,-1]+.1
                    else:
                        changed[1][:,-1] += .15
                    alternate = generate_paths(model,kinds,changed,anchors,innovations=z)
                    if not np.array_equal(y,other):
                        raise ValueError("physical native-prefix and derived-prefix paths differ")
                    records.append(dict(system=case["system"],family=family,seed=seed,origins=origins.tolist(),
                        variable_indices=ids,H=lengths,persistent_scalars=sum(lengths),outputs=list(y.shape),
                        sha256=hashlib.sha256(y.tobytes()).hexdigest(),generation_s=seconds,
                        max_target_change_from_perturbed_aux=float(np.max(np.abs(alternate[...,0]-y[...,0])))))
    if not all(r["max_target_change_from_perturbed_aux"]>1e-12 for r in records):
        raise ValueError("trained physical paths never responded to perturbed allowed context")
    save(DEST/"training_replay.json",dict(schema=SCHEMA,records=records,wall_s=perf_counter()-start,
        metadata="three selected R1 sources re-projected from native trajectories; no development/confirmation scores",
        hashes={str(seed):digest(DEST/f"seed_{seed}.json") for seed in SEEDS},failures=[]))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","prepare","train","replay"))
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--seed",type=int,choices=SEEDS)
    args = p.parse_args()
    if args.stage=="freeze":
        freeze()
        return
    cfg = read(DEST/"config.json")
    if any(digest(Path(n))!=v for n,v in cfg["sources"].items()):
        raise ValueError("frozen source or code changed")
    try:
        if args.stage=="prepare":
            prepare(cfg,args.workers)
        elif args.stage=="train":
            for s in SEEDS if args.seed is None else (args.seed,):
                train(cfg,s)
        else:
            replay(cfg)
    except Exception:
        save(DEST/f"{args.stage}_{int(__import__('time').time())}.failure.json",
             dict(stage=args.stage,seed=args.seed,traceback=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
