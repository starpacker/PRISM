"""Free native Q3 rollouts with fixed physical history layouts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import tomllib

import mdtraj as md
import numpy as np

from prism.geometry import residue_centers
from prism.metrics import path_metrics
from prism.tasks import TaskSpec, observe, reference_tasks
from prism.v3.q3_free_dynamics import LAYOUTS, fit_contact_kernel, forecast_contact
from scripts import v3_audit_atlas_q3_contact as q3
from scripts import v3_audit_atlas_q3_memory as memory


DEST = q3.DEST.with_name("atlas_v3_q3_free_memory_v1")
CONFIG, CATALOG, TRAIN, MODEL, PREFIX, FORECAST, OUTCOMES, SCORES, SUMMARY, AUDIT = (DEST / name for name in (
    "config.json", "references.json.gz", "train_counts.json.gz", "fit.json", "prefixes.json.gz", "forecast.json",
    "reference_paths.json.gz", "scores.json.gz", "summary.json", "audit.json"))
ARMS = tuple(f"{noise}_{layout}" for noise in ("constant","conditional") for layout in LAYOUTS) + ("persistence",)
RUN_SEEDS = (20261128, 20261129, 20261130)
LAYOUT_COMPARISONS = (("moments3","history3"),("moments3","history4"),("moments3","history21"),("history4","history21"))
DIGEST, WRITE, READZ = q3.DIGEST, q3.WRITE, q3.READZ


def tracked_cases():
    cfg = q3.base.frozen()
    canonical = {row["system"]:row for row in q3.base.read(q3.base.CANONICAL)["systems"] if row["dataset"]=="ATLAS"}
    train = cfg["train"]
    by_system = {case["system"]:case for case in train}
    train_seq = {h for case in train for h in case["cluster_seq_hashes"]}
    train_src = {pdb for case in train for pdb in case["cluster_pdb_sources"]}
    sources_by_group = defaultdict(set)
    for system,row in canonical.items():
        sources_by_group[row["cluster"]].add(system[:4])
    cases = []
    for case in cfg["development"]:
        key = case["system"]
        row = canonical[key]
        unseen = case["track"]=="validation_protein"
        if ((row["split"],row["cluster"],row["seq_hash"]) !=
                ("validation" if unseen else "train",case["cluster"],case["seq_hash"])
                or unseen and (case["seq_hash"] in train_seq or sources_by_group[row["cluster"]] & train_src)
                or not unseen and (key not in by_system or case["replica"] not in (2,3))):
            raise ValueError("local Q3 development cohort violates frozen lineage")
        cases.append(case | {"n_residues":row["n_residues"]})
    all_cases = train+cases
    if len(train)!=120 or len(cases)!=111 or len({c["xtc"] for c in all_cases}) != len(all_cases):
        raise ValueError("Q3 rollout registration has wrong cohort or overlapping XTCs")
    return train,cases


def freeze():
    train,dev = tracked_cases()
    parent, _ = q3.registered()
    selected = memory.READZ(memory.PRED)["folds"]
    settings = {tuple(f["half_lives"]) for f in selected}
    if len(settings)!=1:
        raise ValueError("the held R1 memory comparison did not agree on fixed physical half-lives")
    legacy = tomllib.loads(q3.LEGACY_SCORING.read_text())
    cited = [q3.CONFIG,q3.CATALOG,q3.PREFIX,memory.CONFIG,memory.PRED,q3.base.CANONICAL,q3.base.CONFIG,q3.LEGACY_SCORING,
             Path(q3.__file__),Path(__file__),Path("prism/v3/q3_free_dynamics.py"),
             Path("prism/v3/physical_moment_memory.py"),Path("prism/metrics.py"),Path("prism/tasks.py")]
    WRITE(CONFIG,dict(commit=q3.support.git("rev-parse","HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())):DIGEST(p) for p in cited},
        train_clusters=sorted({c["cluster"] for c in train}),
        dev=[{k:c[k] for k in ("system","cluster","track","replica","pdb_sha256","xtc_stat","seq_hash")} for c in dev],
        observed=parent["observed"],horizon=parent["horizon"],stride_ns=parent["stride_ns"],
        origin_stride=parent["score_stride"],lags=legacy["acf_lags"],lead_counts=legacy["horizons_steps"],
        half_lives=list(next(iter(settings))),ridge=.001,pooling=32,recursions=[0,1,4,12,24,48],arms=ARMS,
        layouts={a:8*h for a,h in LAYOUTS.items()},seed=20261128,seeds=RUN_SEEDS,draws=8,bootstrap_draws=5000,
        normalization="Median within-query standard deviation across original R1 train Q3 traces; fixed across all arms and tracks. "
                      "An unseen query has no fitted reference scale. Original W1/scale and ACF RMSE formula and lags are unchanged.",
        cohort="Diagnostic only on previously registered ATLAS development 51 unseen protein trajectories and 30 R2 + 30 R3. "
               "R2/R3 share proteins with training R1 but no frames. Canonical confirmation does not enter any phase.",
        task="Exact original static pair address and mass-center Q3 readout. 2 ns initial information, 0.1 ns step, "
             "1 and 5 ns existing score lengths. Nonoverlapping windows use the same grid as the prior R1 opportunity diagnostic.",
        design="Four frozen representations crossed with constant versus level/activity-conditioned innovation. "
               "The same pooled linear next-step drift is used for both innovation variants of each layout. "
               "Set memory times from the earlier R1 diagnostic and fit all parameters on R1 only. "
               "The generation loop receives only retained layout, integer edge count and paired innovations.",
        acceptance="Record finite metrics and all missing/failing rows on every track. First audit task-independent dynamics and "
                   "rank transfer, with original 5 ns W1+ACF main metric and no test-derived selection. This fixed-layout "
                   "diagnostic does not change the prior spatial training or end-to-end GO thresholds."))


def registered():
    cfg = q3.base.read(CONFIG)
    if any(DIGEST(Path(p))!=value for p,value in cfg["sources"].items()):
        raise ValueError("Q3 rollout dependencies changed")
    train,dev = tracked_cases()
    return cfg,train,dev


def task_catalog(job):
    cfg, root, case = job
    centers, _, _, addresses = q3.read_reference(root,case)
    tasks = [t for t in reference_tasks(centers,cfg["horizon"]*cfg["stride_ns"],.8,4) if t.name.startswith("Q3.")]
    entries = [dict(task=asdict(t),names=[[addresses[i],addresses[j]] for i,j in t.pairs]) for t in tasks]
    if len(entries)!=2:
        raise ValueError("Q3 development system did not admit the two old static task types")
    return dict(system=case["system"],cluster=case["cluster"],pdb=case["pdb_sha256"],query=entries)


def bind(workers):
    cfg,train,dev = registered()
    q3.committed(CONFIG)
    root = q3.base.deploy.source_root()
    roster = {c["system"]:c for c in train+dev}
    started = perf_counter()
    catalog = q3.support.parallel(task_catalog,((cfg,root,c) for c in roster.values()),workers)
    parent = {r["system"]:r for r in READZ(q3.CATALOG)["rows"]}
    prior = q3.base.read(q3.LEGACY)["systems"]
    training_parity,old_parity = 0,0
    for r in catalog:
        if r["system"] in parent:
            expected = parent[r["system"]]["records"]
            for one,old in zip(r["query"],expected,strict=True):
                if list(map(list,one["task"]["pairs"]))!=old["task"]["pairs"] or one["names"]!=old["names"]:
                    raise ValueError("frozen R1 reference mapping changed")
                training_parity+=1
        if r["system"] in prior:
            legacy = {t["name"]:t for t in prior[r["system"]]["tasks"] if t["name"].startswith("Q3.")}
            for one in r["query"]:
                if list(map(list,one["task"]["pairs"]))!=legacy[one["task"]["name"]]["pairs"]:
                    raise ValueError("original Q3 query edges changed")
                old_parity+=1
    q3.seal(CATALOG,dict(config=DIGEST(CONFIG),rows=catalog,training_parity=training_parity,
                         legacy_parity=old_parity,wall_s=perf_counter()-started))


def identify(case):
    return [case["track"],case["system"],case["replica"]]


def counts(centers, entry, addresses):
    task = TaskSpec(**entry["task"])
    if [[addresses[i],addresses[j]] for i,j in task.pairs]!=entry["names"]:
        raise ValueError("Q3 native residue address changed")
    values = observe(task,None,None,centers)
    return np.rint(len(task.pairs)*values).astype(int),len(task.pairs)


def source_job(job):
    cfg,root,case,catalog,part = job
    start = perf_counter()
    replica,stride = q3.base.kernel.geometry(root,case)
    _,masses,ids,addresses = q3.read_reference(root,case)
    size = (replica.n_frames-1)//stride+1
    origins = list(range(cfg["observed"]-1,size-cfg["horizon"],cfg["origin_stride"]))
    if part=="train":
        centers = q3.measured_centers(replica,stride,masses,ids)
    else:
        width = cfg["observed"] if part=="prefix" else cfg["horizon"]
        starts = np.array(origins)-width+1 if part=="prefix" else np.array(origins)+1
        gathered = []
        with md.open(str(replica.path)) as trajectory:
            for frame in starts:
                trajectory.seek(int(frame*stride))
                xyz,times,_,_ = trajectory.read(n_frames=width,stride=stride)
                expected = replica.time_origin_ns+(frame+np.arange(width))*stride*replica.dt_ns
                if len(xyz)!=width or not np.allclose(times.astype(float)/1000,expected,atol=1e-5,rtol=0):
                    raise ValueError("Q3 translated window times changed")
                gathered.append(residue_centers(xyz,masses,ids))
        centers = np.stack(gathered)
    queries = []
    for query in catalog["query"]:
        measured,n = counts(centers,query,addresses)
        queries.append(dict(task=query["task"]["name"],edges=n,counts=measured.tolist()))
    if q3.base.coverage._tag(replica.path)!=case["xtc_stat"]:
        raise ValueError("source XTC changed during Q3 rollout measurement")
    return dict(identity=identify(case),cluster=case["cluster"],origins=origins,queries=queries,seconds=perf_counter()-start)


def collect(part,workers):
    cfg,train,dev = registered()
    q3.committed(CONFIG,CATALOG)
    if part=="outcomes":
        q3.committed(FORECAST)
        check_files(q3.base.read(FORECAST))
    finish = {"train":TRAIN,"prefix":PREFIX,"outcomes":OUTCOMES}[part]
    roster = train if part=="train" else dev
    catalog = {r["system"]:r for r in READZ(CATALOG)["rows"]}
    root = q3.base.deploy.source_root()
    started = perf_counter()
    rows = q3.support.parallel(source_job,((cfg,root,c,catalog[c["system"]],part) for c in roster),workers)
    q3.seal(finish,dict(config=DIGEST(CONFIG),catalog=DIGEST(CATALOG),part=part,rows=rows,workers=workers,
                         wall_s=perf_counter()-started,worker_s=sum(r["seconds"] for r in rows)))


def fit():
    cfg,train,_ = registered()
    q3.committed(TRAIN)
    source = READZ(TRAIN)
    if source["config"]!=DIGEST(CONFIG) or {tuple(r["identity"]) for r in source["rows"]}!={tuple(identify(c)) for c in train}:
        raise ValueError("Q3 kernels received non-R1 data")
    traces = [(np.asarray(q["counts"])/q["edges"],q["edges"]) for row in source["rows"] for q in row["queries"]]
    normalization = float(np.median([values.std() for values,_ in traces]))
    if normalization<=1e-12:
        raise ValueError("Q3 has no native R1 variation")
    started = perf_counter()
    kernels = {layout:fit_contact_kernel(traces,layout,width=cfg["observed"],dt_ns=cfg["stride_ns"],
        half_lives=cfg["half_lives"],ridge=cfg["ridge"],pooling=cfg["pooling"],recursions=cfg["recursions"])
        for layout in LAYOUTS}
    WRITE(MODEL,dict(config=DIGEST(CONFIG),train=DIGEST(TRAIN),kernels=kernels,normalization=normalization,
                     queries=len(traces),wall_s=perf_counter()-started))


def rollout_rows(cfg, model, prefix):
    queries = []
    timings = Counter()
    for q in prefix["queries"]:
        initial = np.asarray(q["counts"])
        by_seed = []
        for seed in cfg["seeds"]:
            pairing = np.random.default_rng(q3.paired.seed_for(*prefix["identity"],q["task"],seed))
            shape = len(initial),cfg["draws"],cfg["horizon"]
            noise = pairing.standard_normal(shape)
            output = []
            for arm in ARMS:
                tick = perf_counter()
                if arm=="persistence":
                    prediction = np.broadcast_to(initial[:,-1,None,None],shape).astype(np.uint16)
                else:
                    kind,layout = arm.split("_",1)
                    prediction = forecast_contact(model["kernels"][layout],initial/q["edges"],q["edges"],noise,
                                                   state_noise=kind=="conditional")
                timings[arm] += perf_counter()-tick
                output.append(prediction)
            by_seed.append(np.stack(output))
        queries.append(np.stack(by_seed))
    return np.stack(queries),dict(timings)


def chunk_path(identity):
    return DEST/"paths"/f"{identity[0]}__{identity[1]}__R{identity[2]}.npz"


def rollout_job(job):
    cfg,model,prefix = job
    started = perf_counter()
    counts,timings = rollout_rows(cfg,model,prefix)
    path = chunk_path(prefix["identity"])
    with path.open("xb") as handle:
        np.savez_compressed(handle,counts=counts)
    return dict(identity=prefix["identity"],file=str(path),sha256=DIGEST(path),windows=len(prefix["origins"]),
                 worker_s=perf_counter()-started,timings=timings)


def forecast(workers):
    cfg,_,dev = registered()
    q3.committed(MODEL,PREFIX)
    source,model = READZ(PREFIX),q3.base.read(MODEL)
    if (model["config"]!=DIGEST(CONFIG) or source["config"]!=DIGEST(CONFIG) or model["train"]!=DIGEST(TRAIN)
            or {tuple(r["identity"]) for r in source["rows"]}!={tuple(identify(c)) for c in dev}):
        raise ValueError("forecast inputs changed frozen Q3 lineage")
    (DEST/"paths").mkdir(parents=True,exist_ok=True)
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        chunks = list(pool.map(rollout_job,((cfg,model,r) for r in source["rows"])))
    WRITE(FORECAST,dict(config=DIGEST(CONFIG),prefix=DIGEST(PREFIX),model=DIGEST(MODEL),chunks=chunks,
                        wall_s=perf_counter()-started,workers=workers))


def check_files(seal):
    if (seal["config"],seal["prefix"],seal["model"])!=tuple(DIGEST(p) for p in (CONFIG,PREFIX,MODEL)):
        raise ValueError("forecast no longer matches registered Q3 inputs")
    if any(DIGEST(Path(c["file"]))!=c["sha256"] for c in seal["chunks"]):
        raise ValueError("sealed Q3 paths changed")


def compare_job(job):
    cfg,normalization,chunk,truth = job
    started = perf_counter()
    with np.load(chunk["file"]) as packed:
        generated = packed["counts"]
    rows=[]
    for q,arms in zip(truth["queries"],generated,strict=True):
        reference = np.asarray(q["counts"],dtype=float)/q["edges"]
        for si,seed in enumerate(cfg["seeds"]):
            for ai,arm in enumerate(ARMS):
                paths = arms[si,ai].astype(float)/q["edges"]
                for lead in cfg["lead_counts"]:
                    m = path_metrics(reference[:,:lead],paths[:,:,:lead],normalization,[x for x in cfg["lags"] if x<lead])
                    w1,acf = m["w1_normalized"],m["acf_rmse"]
                    primary = None if w1 is None or acf is None else (w1+acf)/2
                    rows.append(dict(identity=truth["identity"],cluster=truth["cluster"],task=q["task"],seed=seed,arm=arm,
                                     steps=lead,windows=len(reference),primary=primary,**m))
    return rows,perf_counter()-started


def aggregate(cfg, rows):
    tracks = sorted({r["identity"][0] for r in rows})
    result = {}
    for track in tracks:
        for steps in cfg["lead_counts"]:
            subset = [r for r in rows if r["identity"][0]==track and r["steps"]==steps]
            values = defaultdict(dict)
            for row in subset:
                key = (row["cluster"],row["task"],row["seed"])
                values[key][row["arm"]] = row
            shared = [pair for pair in values.values() if all(pair[a]["primary"] is not None for a in ARMS[:-1])]
            metrics = {}
            for arm in ARMS:
                select = [r for r in subset if r["arm"]==arm]
                metrics[arm] = dict(attempted=len(select),finite=sum(r["primary"] is not None for r in select),
                                    failures=sum(r["failed_paths"] for r in select))
                for field in ("primary","w1_normalized","acf_rmse","path_energy_normalized"):
                    chosen = select if arm=="persistence" else [v[arm] for v in shared]
                    retained = [(r["cluster"],r[field]) for r in chosen if r[field] is not None]
                    metrics[arm][field] = float(q3.support.equal_clusters(retained).mean()) if retained else None
            paired = {}
            items = [(f"{k}_{x}",f"{k}_{y}") for k in ("constant","conditional") for x,y in LAYOUT_COMPARISONS]
            items.extend((f"conditional_{a}",f"constant_{a}") for a in LAYOUTS)
            for a,b in items:
                if not shared:
                    paired[f"{a}-{b}"]=None
                    continue
                d = q3.support.equal_clusters((pair[a]["cluster"],pair[a]["primary"]-pair[b]["primary"]) for pair in shared)
                draws = np.random.default_rng(cfg["seed"]).integers(len(d),size=(cfg["bootstrap_draws"],len(d)))
                paired[f"{a}-{b}"] = dict(delta=float(d.mean()),ci=np.quantile(d[draws].mean(1),[.025,.975]).tolist())
            result[f"{track}/{steps}"] = dict(clusters=len({r["cluster"] for r in subset}),attempted_pairs=len(values),
                                              common_finite=len(shared),means=metrics,paired=paired)
    return result


def score(workers):
    cfg,_,dev = registered()
    q3.committed(FORECAST,OUTCOMES)
    seal = q3.base.read(FORECAST)
    check_files(seal)
    outcome,prefix = READZ(OUTCOMES),READZ(PREFIX)
    if any(m["config"]!=DIGEST(CONFIG) or m["catalog"]!=DIGEST(CATALOG) for m in (outcome,prefix)):
        raise ValueError("Q3 observed/future labels changed source")
    reference = {tuple(r["identity"]):r for r in outcome["rows"]}
    for start in prefix["rows"]:
        finish = reference[tuple(start["identity"])]
        if (start["origins"]!=finish["origins"] or [(q["task"],q["edges"]) for q in start["queries"]]
                != [(q["task"],q["edges"]) for q in finish["queries"]]):
            raise ValueError("Q3 observed and future windows do not share identical identities")
    if set(reference)!={tuple(identify(c)) for c in dev}:
        raise ValueError("rollout reference includes another trajectory")
    scale = q3.base.read(MODEL)["normalization"]
    started = perf_counter()
    jobs = ((cfg,scale,c,reference[tuple(c["identity"])]) for c in seal["chunks"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        scored = list(pool.map(compare_job,jobs))
    rows=[r for result,_ in scored for r in result]
    q3.seal(SCORES,dict(seal=DIGEST(FORECAST),outcomes=DIGEST(OUTCOMES),rows=rows))
    WRITE(SUMMARY,dict(scores=DIGEST(SCORES), normalization=scale,tracks=aggregate(cfg,rows),
                       rows=len(rows),wall_s=perf_counter()-started,worker_s=sum(t for _,t in scored)))


def verify(workers):
    cfg,_,dev = registered()
    seal,model = q3.base.read(FORECAST),q3.base.read(MODEL)
    check_files(seal)
    prefixes = {tuple(row["identity"]):row for row in READZ(PREFIX)["rows"]}
    truth = {tuple(row["identity"]):row for row in READZ(OUTCOMES)["rows"]}
    stored = READZ(SCORES)
    expected = defaultdict(list)
    for row in stored["rows"]:
        expected[tuple(row["identity"])].append(row)
    started = perf_counter()
    catalog = {r["system"]:r for r in READZ(CATALOG)["rows"]}
    root = q3.base.deploy.source_root()
    native_jobs = ((cfg,root,case,catalog[case["system"]],part) for case in dev for part in ("prefix","outcomes"))
    jobs = ((cfg,model,c,prefixes[tuple(c["identity"])],truth[tuple(c["identity"])]) for c in seal["chunks"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,replayed in enumerate(pool.map(source_job,native_jobs)):
            native = (prefixes if i%2==0 else truth)[tuple(replayed["identity"])]
            if any(value!=native[key] for key,value in replayed.items() if key!="seconds"):
                raise ValueError("native Q3 prefix or future did not reproduce")
        totals= [n for identity,replayed,n in pool.map(verify_job,jobs)
                 if check_score_replay(replayed,expected[tuple(identity)])]
    if len(totals)!=len(prefixes) or q3.base.read(SUMMARY)["tracks"]!=aggregate(cfg,stored["rows"]):
        raise ValueError("checked rollout aggregates differ")
    WRITE(AUDIT,dict(trajectories=len(totals),exact_contacts=sum(totals),scores=len(stored["rows"]),
                     wall_s=perf_counter()-started,exact=True))


def check_score_replay(actual,expected):
    if actual!=expected:
        raise ValueError("sealed Q3 scores did not reproduce")
    return True


def verify_job(job):
    cfg,model,chunk,prefix,truth = job
    actual,_ = rollout_rows(cfg,model,prefix)
    with np.load(chunk["file"]) as saved:
        np.testing.assert_array_equal(actual,saved["counts"])
    replayed,_ = compare_job((cfg,model["normalization"],chunk,truth))
    return chunk["identity"],replayed,actual.size


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    choices=("freeze","bind","train","fit","prefix","forecast","outcomes","score","verify")
    parser.add_argument("stage",choices=choices)
    parser.add_argument("--workers",type=int,default=12)
    args=parser.parse_args()
    if args.stage in ("freeze","fit"):
        {"freeze":freeze,"fit":fit}[args.stage]()
    elif args.stage in ("train","prefix","outcomes"):
        collect(args.stage,args.workers)
    else:
        {"bind":bind,"forecast":forecast,"score":score,"verify":verify}[args.stage](args.workers)
