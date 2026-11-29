"""Test exact T07 distance partner replacement and held-source replica transfer."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import h5py
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from scripts import v3_screen_t07_oriented_contacts as prior


base, geometry = prior.base, prior.contact
READ, READZ, WRITE, SEAL, DIGEST, COMMITTED = prior.READ, prior.READZ, prior.WRITE, prior.SEAL, prior.DIGEST, prior.COMMITTED
DEST = prior.DEST.with_name("mdcath_v3_t07_distance_transfer_v1")
CONFIG, PREFIX, PRED, RAW, SUMMARY, AUDIT = (DEST / n for n in (
    "config.json", "prefixes.json.gz", "predictions.json.gz", "scores.json.gz", "summary.json", "audit.json"))
MODELS = ("plain", "target_derived", "distance", "distance_swap")
ARMS = (*MODELS, "fixed_swap")
ROLES = ("pooled", "within", "cross")


def freeze():
    old, _, _ = prior.registered()
    sources = (Path(__file__), prior.CONFIG, prior.PREFIX, prior.PRED, prior.RAW, prior.AUDIT)
    fields = ("sequence_folds", "temperatures", "seed", "hgb", "primary_interval", "bootstrap_draws",
              "brier_minimum", "metric", "label", "horizon_ns", "resolution_ns")
    WRITE(CONFIG, dict(**{k: old[k] for k in fields}, commit=base.prior.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): DIGEST(p) for p in sources},
        arms=ARMS, evaluation_roles=ROLES, target_bytes=6, distance_bytes=22,
        measurement="Use the original named O–N pairs and the already archived alternative partner bindings. "
                    "Project the same distance transformation for both on authorized original three-frame prefixes. "
                    "Retain all three exact target counts and the distance's latest value and single-step change. "
                    "Refit a separate swap arm and apply the frozen original-support model to the swapped values.",
        split="For each temperature and held sequence/source fold, fit on the other four folds using pooled "
              "replicas, training replica 0 only, or training replica 1 only. Apply each model to both replicas "
              "of the held group and score within-replica and cross-replica estimates on identical windows "
              "with matched single-replica training budgets. Use both exact H3 and same-width target-derived "
              "transforms as controls. Match previous pooled distance and H3 probabilities exactly.",
        evidence="Use the unchanged 16 ns terminal Brier and scope. This is a follow-up within the exposed "
                 "R1 sequence-held cohorts, not an independent development or confirmation track. The "
                 "450 K signal is a prior observation tested against stronger same-operator and replica controls."))


def config():
    cfg = READ(CONFIG)
    if any(DIGEST(Path(p)) != sha for p, sha in cfg["sources"].items()):
        raise ValueError("T07 distance-transfer inputs changed after registration")
    _, _, cases = prior.registered()
    return cfg,cases


def rebind(program, addresses, names):
    by_key = defaultdict(list)
    for i, (residue, name) in enumerate(zip(addresses, names, strict=True)):
        by_key[tuple(residue), name].append(i)
    result = []
    for pair in program:
        atoms = []
        for res, name in pair:
            options = by_key[tuple(res),name]
            if len(options) != 1:
                raise ValueError("missing or ambiguous frozen T07 atom")
            atoms.append(options[0])
        result.append(atoms)
    return np.asarray(result,dtype=int)


def measurement_job(job):
    case, previous = job
    tick = perf_counter()
    path = base.root()/case["file"]
    if base.t07._tag(path) != case["file_stat"]:
        raise ValueError("distance transfer raw source changed")
    out = []
    with h5py.File(path,"r") as file:
        stored = base.md_group(file)
        reference, _, _, addresses, names = prior.atom_addresses(stored,case)
        mappings = {q:{k:rebind(p["physical"][k],addresses,names) for k in ("main","swap")}
                    for q,p in previous["programs"].items()}
        match = []
        for q, m in mappings.items():
            if len(m["main"]) != len(m["swap"]) or set(map(tuple,m["main"])) & set(map(tuple,m["swap"])):
                raise ValueError("distance swap changed capacity or reused a primary pair")
            d, alt = (np.linalg.norm(reference[v[:,1]]-reference[v[:,2]],axis=1) for v in m.values())
            match.append(dict(query=q,pairs=len(d),mean_mismatch_nm=float(abs(d-alt).mean())))
        groups = defaultdict(list)
        for row in previous["traces"]:
            groups[row["temp"],row["replica"]].append(row)
        for (temp,replica), rows in groups.items():
            origin = [np.asarray(r["origins"],dtype=int)[:,None] - np.arange(2,-1,-1) for r in rows]
            frames = np.unique(np.concatenate(origin))
            source = stored[str(temp)][str(replica)]["coords"]
            if frames[0] < 0 or frames[-1] >= len(source) or source.shape[1] != len(reference):
                raise ValueError("distance transfer crossed valid frame or atom ranges")
            xyz = np.asarray(source[frames],dtype=float)/10.
            for q, required in zip(rows,origin,strict=True):
                lookup = np.searchsorted(frames,required)
                aliases = mappings[q["query"]]
                distance = geometry.measure(xyz,aliases["main"])[0][lookup]
                swap = geometry.measure(xyz,aliases["swap"])[0][lookup]
                expected = np.asarray(q["features"])[:,0,:]
                original = np.stack((distance[:,-1],distance[:,-1]-distance[:,-2]),axis=-1)
                valid = np.asarray(q["valid"])
                if not valid.all() or not np.array_equal(original,expected):
                    raise ValueError("old distance observable failed exact projection")
                observed = np.stack((swap[:,-1],swap[:,-1]-swap[:,-2]),axis=-1)
                if not np.isfinite(observed).all():
                    raise ValueError("distance swap produced an invalid observable")
                out.append(dict(temp=temp,replica=replica,query=q["query"],origins=q["origins"],distance_swap=observed.tolist()))
    if base.t07._tag(path) != case["file_stat"]:
        raise ValueError("distance transfer source changed during read-only projection")
    return dict(cluster=case["cluster"],match=match,rows=out,worker_s=perf_counter()-tick)


def project(workers):
    _,cases = config()
    COMMITTED(CONFIG)
    original = {r["cluster"]:r for r in READZ(prior.PREFIX)["records"]}
    tick = perf_counter()
    live = base.prior.parallel(measurement_job,((c,original[c["cluster"]]) for c in cases),workers)
    SEAL(PREFIX,dict(config=DIGEST(CONFIG),records=live,wall_s=perf_counter()-tick,
                     worker_s=sum(r["worker_s"] for r in live)))


def membership(ids, folds, held, replica=None):
    group = np.array([folds[key[0]] for key in ids])
    train = group != held
    if replica is not None:
        train &= np.array([key[2] == replica for key in ids])
    return np.flatnonzero(train), np.flatnonzero(group==held)


def inputs():
    cfg,_ = config()
    COMMITTED(PREFIX)
    projected = READZ(PREFIX)
    if projected["config"] != DIGEST(CONFIG):
        raise ValueError("T07 swapped distance input seal changed")
    old = READZ(prior.PREFIX)["records"]
    swap = {(r["cluster"],q["temp"],q["replica"],q["query"],start): x
            for r in projected["records"] for q in r["rows"]
            for start,x in zip(q["origins"],q["distance_swap"],strict=True)}
    tables = {}
    for t in cfg["temperatures"]:
        ids, mask, x = prior.table(old,t)
        if not mask.all():
            raise ValueError("replay moved outside the original T07 complete mapping support")
        arrays = {a:x[a] for a in MODELS if a != "distance_swap"}
        arrays["distance_swap"] = np.column_stack((x["distance"][:,:-2],[swap.pop(key) for key in ids]))
        tables[t] = ids,arrays
    if swap:
        raise ValueError("T07 partner swap risk windows do not match original")
    return tables


def fit_job(job):
    cfg,temp,fold,rep,data,labels = job
    start = perf_counter()
    ids,x = data
    train,test = membership(ids,cfg["sequence_folds"],fold,rep)
    y = [labels[ids[i]] is not None for i in train]
    if len({ids[i][0] for i in train} & {ids[i][0] for i in test}):
        raise ValueError("same sequence/source entered fit and score")
    models = {a:HistGradientBoostingClassifier(**cfg["hgb"]).fit(x[a][train],y) for a in MODELS}
    p = {a:models[a].predict_proba(x[a][test])[:,1].tolist() for a in MODELS}
    p["fixed_swap"] = models["distance"].predict_proba(x["distance_swap"][test])[:,1].tolist()
    tag = "both" if rep is None else f"r{rep}"
    path = DEST/f"fit_{temp}_{fold}_{tag}.joblib"
    with path.open("xb") as f:
        joblib.dump(models,f,compress=3)
    return dict(temp=temp,fold=fold,replica=rep,keys=[ids[i] for i in test],p=p,fit_n=len(train),events=sum(y),
                fit_groups=sorted({ids[i][0] for i in train}),model=str(path),sha=DIGEST(path),seconds=perf_counter()-start)


def predict(workers):
    cfg,_ = config()
    tables = inputs()
    labels = base.locked_label_index()
    tick = perf_counter()
    jobs = ((cfg,t,f,rep,data,{k:labels[k] for k in data[0] if cfg["sequence_folds"][k[0]]!=f
                               and (rep is None or k[2]==rep)})
            for t,data in tables.items() for f in range(5) for rep in (None,0,1))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        blocks = list(pool.map(fit_job,jobs))
    SEAL(PRED,dict(config=DIGEST(CONFIG),prefix=DIGEST(PREFIX),folds=blocks,wall_s=perf_counter()-tick,
                   worker_s=sum(r["seconds"] for r in blocks)))


def sealed():
    p = READZ(PRED)
    COMMITTED(PRED,*(Path(f["model"]) for f in p["folds"]))
    if (p["config"],p["prefix"]) != (DIGEST(CONFIG),DIGEST(PREFIX)) or any(
            DIGEST(Path(r["model"]))!=r["sha"] for r in p["folds"]):
        raise ValueError("T07 transfer prediction seal changed")
    return p


def score_rows(predictions):
    labels = base.locked_label_index()
    prior_prob = {(f["temp"],f["fold"]):f for f in prior.sealed()["folds"]}
    joined = {}
    for block in predictions["folds"]:
        old = prior_prob[block["temp"],block["fold"]]
        if block["keys"] != old["ids"] or (block["replica"] is None and any(
                block["p"][a]!=old["probabilities"][a] for a in ("plain","distance","target_derived"))):
            raise ValueError("pooled T07 exact matched-offset reference changed")
        for i, raw in enumerate(block["keys"]):
            key = tuple(raw)
            if key[0] in block["fit_groups"]:
                raise ValueError("scored sequence/source entered fit")
            role = "pooled" if block["replica"] is None else "within" if key[2] == block["replica"] else "cross"
            row = joined.setdefault(key,dict(key=raw,onset=labels[key],loss={}))
            if role in row["loss"]:
                raise ValueError("duplicate T07 replica-transfer prediction")
            event = row["onset"] is not None
            row["loss"][role] = {a:(v[i]-event)**2 for a,v in block["p"].items()}
    rows = list(joined.values())
    if len(rows)!=21596 or set(labels)!=set(joined) or any(set(row["loss"])!=set(ROLES) for row in rows):
        raise ValueError("replica-transfer score changed the original risk denominator")
    return rows


def summarize(cfg, rows):
    results = {}
    for temp in cfg["temperatures"]:
        temperature = {}
        for rep in ("all",0,1):
            cohort = [r for r in rows if r["key"][1]==temp and (rep=="all" or r["key"][2]==rep)]
            matrix = base.prior.equal_clusters((r["key"][0],[[r["loss"][role][a] for a in ARMS]
                    for role in ROLES]) for r in cohort)
            bootstrap = np.random.default_rng(cfg["seed"]).integers(len(matrix),size=(cfg["bootstrap_draws"],len(matrix)))
            resamples = matrix[bootstrap].mean(axis=1)
            alpha = (1-cfg["primary_interval"])/2
            report = {}
            for i, role in enumerate(ROLES):
                effects = {}
                for ref in ("plain","target_derived","distance_swap","fixed_swap"):
                    d = matrix[:,i,ARMS.index("distance")]-matrix[:,i,ARMS.index(ref)]
                    effects[ref] = dict(delta=float(d.mean()),ci=np.quantile(d[bootstrap].mean(axis=1),[alpha,1-alpha]).tolist())
                report[role] = dict(means=dict(zip(ARMS,matrix[:,i].mean(0),strict=True)),distance=effects)
            dist = ARMS.index("distance")
            change = matrix[:,2,dist]-matrix[:,1,dist]
            report["cross_minus_within"] = dict(delta=float(change.mean()),ci=np.quantile(
                resamples[:,2,dist]-resamples[:,1,dist],[alpha,1-alpha]).tolist())
            report["clusters"]=len(matrix)
            report["windows"]=len(cohort)
            temperature[str(rep)]=report
        results[str(temp)] = temperature
    return results


def score():
    cfg,_ = config()
    tick = perf_counter()
    rows = score_rows(sealed())
    SEAL(RAW,rows)
    WRITE(SUMMARY,dict(forecasts=DIGEST(PRED),score=DIGEST(RAW),tracks=summarize(cfg,rows),wall_s=perf_counter()-tick))


def verify(workers):
    cfg,cases = config()
    COMMITTED(SUMMARY,RAW)
    p = sealed()
    old = {r["cluster"]:r for r in READZ(prior.PREFIX)["records"]}
    projections = {r["cluster"]:r for r in READZ(PREFIX)["records"]}
    for r in base.prior.parallel(measurement_job,((c,old[c["cluster"]]) for c in cases),workers):
        stored = projections.pop(r["cluster"])
        if any(stored[k]!=v for k,v in r.items() if k!="worker_s"):
            raise ValueError("T07 original atom swap projection changed")
    if projections:
        raise ValueError("replica transfer projection lost an original source")
    tables = inputs()
    count = 0
    for f in p["folds"]:
        ids,x = tables[f["temp"]]
        _, ix = membership(ids,cfg["sequence_folds"],f["fold"],f["replica"])
        if [list(ids[i]) for i in ix]!=f["keys"]:
            raise ValueError("replica transfer replay changed held groups")
        model = joblib.load(f["model"])
        probabilities = {a:m.predict_proba(x[a][ix])[:,1].tolist() for a,m in model.items()}
        probabilities["fixed_swap"] = model["distance"].predict_proba(x["distance_swap"][ix])[:,1].tolist()
        if probabilities!=f["p"]:
            raise ValueError("T07 frozen distance-transfer probabilities changed")
        count += len(ix)*len(probabilities)
    rows = score_rows(p)
    if rows!=READZ(RAW) or summarize(cfg,rows)!=READ(SUMMARY)["tracks"]:
        raise ValueError("replica-transfer original scores did not replay")
    WRITE(AUDIT,dict(exact=True,native_groups=len(cases),windows=len(rows),probabilities=count,
                     frozen_models=len(p["folds"]),pooled_reference_exact=True))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","project","predict","score","verify"))
    cli.add_argument("--workers",type=int,default=16)
    args=cli.parse_args()
    if args.stage in ("project","predict","verify"):
        {"project":project,"predict":predict,"verify":verify}[args.stage](args.workers)
    else:
        {"freeze":freeze,"score":score}[args.stage]()
