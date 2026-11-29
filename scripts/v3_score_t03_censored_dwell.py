"""Isolate residence age truncation and censoring in the frozen T03 rollout critic."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from prism.v2.proposed_t03_rollout import bridge_angles
from prism.v3 import angular_censor as memory
from scripts import v3_score_t03_angular_dwell as previous


base, matrix, readz, digest, write = previous.base, previous.matrix, previous.READZ, previous.DIGEST, previous.WRITE
artifact, parent, dwell, phase = previous.artifact, previous.parent, previous.dwell, previous.phase
DEST = previous.DEST.with_name("atlas_v3_t03_censored_dwell_v1")
CONFIG, FIT, MODEL, PRED, RAW, SUMMARY, DIAGNOSTIC, AUDIT = (DEST/n for n in (
    "config.json", "fit.json", "departure.joblib", "forecasts.json.gz", "scores.json.gz", "summary.json",
    "native_hazard.json", "audit.json"))
ARMS = ("cap71", "signed21", "signed71")
LAYOUTS = previous.LAYOUTS
ARCHIVE = ("dwell", "dwell_frozen_activity", "ar_var", "phase_mixture")
ARM_CONFIG = {"cap71": (71, False), "signed21": (21, True), "signed71": (71, True)}
TRUTH = parent.REFERENCE/"raw.json.gz"


def freeze():
    cfg, _, _ = previous.registered()
    sources = (Path(__file__), Path(memory.__file__), Path(dwell.__file__), Path(phase.__file__),
               Path(previous.__file__), previous.CONFIG, previous.FIT, previous.MODEL, previous.PREFIX,
               previous.TRAIN, previous.PRED, previous.RAW, parent.DEST/"fit.json")
    write(CONFIG, dict(commit=artifact.support.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in sources},
        rollout={k:cfg[k] for k in ("seeds","draws","history","horizon","stride_ns","decay","age_cap","criteria","tracks")},
        truth_sha=cfg["reference_sha256"], layouts=LAYOUTS, arms=ARM_CONFIG, archived=ARCHIVE, state_bytes=24,
        experimental="Factorial age cap 21/71 and sign marker, with the archived original as 21 unsigned cell. "
                     "A negative elapsed count means no observed entry since the start of the 21-frame prefix; "
                     "that lower bound advances only while the simulated angular region remains unchanged. "
                     "After a simulated region change, the observed run age is reset to positive one.",
        fit="Refit only the departure classifier on the identical 10,080 R1 physical blocks. Match hyperparameters. "
            "Leave conditional destination and angular emission frozen; their inputs retain the original capped, "
            "unsigned age chart. One extra deterministic classifier feature for all new models measures sign.",
        assessment="Use original 49-lead Brier, original two layouts and registered thresholds, common innovations "
                   "and original bridge. Rank reversals vs both legacy AR/VAR and representation remain separate. "
                   "Log conditional native departure by known/censored elapsed-age groups after free paths are sealed. "
                   "Parent tight state uses exactly the same 21 observations and persistent bytes. Historical AR/VAR "
                   "rank comparison uses three samples; historical VAR21 is a larger-storage direct reference. "
                   "Only previously exposed development tracks; final confirmation is excluded."))


def registered():
    cfg = base.read(CONFIG)
    if any(digest(Path(p)) != h for p,h in cfg["sources"].items()):
        raise ValueError("a frozen T03 residence experiment input was changed")
    return cfg


def fit():
    cfg = registered()
    artifact.committed(CONFIG)
    rc = cfg["rollout"]
    r1, _, _ = previous.registered()
    data = readz(previous.TRAIN)["rows"]
    if len(data)!=120 or {r["cluster"] for r in data} != set(r1["r1_clusters"]):
        raise ValueError("residence variants must use the exact original R1 groups")
    items = [a for row in data for a in row["mapped"]]
    blocks = np.concatenate([np.asarray(a["blocks"]) for a in items])
    families = np.concatenate([np.full(len(a["blocks"]),a["family"]) for a in items])
    static = np.concatenate([np.repeat(np.asarray(a["static"])[None],len(a["blocks"]),axis=0) for a in items])
    old = previous.joblib.load(previous.MODEL)
    options, census = {}, {}
    tick = perf_counter()
    labels = (phase.physical_states(blocks[:, rc["history"]:]) !=
              phase.physical_states(blocks[:, rc["history"]-1:-1])).T.ravel()
    for arm,(cap,signed) in cfg["arms"].items():
        settings = dict(age_cap=cap, decay=rc["decay"])
        state = memory.initialize(blocks[:,:rc["history"]], signed=signed, **settings)
        design = []
        start = perf_counter()
        for angle in blocks[:,rc["history"]:].T:
            design.append(memory.history_features(state,static,families,legacy_cap=rc["age_cap"])[0])
            state = memory.advance(state,angle,**settings)
        x = np.concatenate(design)
        if len(x)!=len(labels) or len(x)!=504000:
            raise ValueError("residence classifier altered the original training transitions")
        with threadpool_limits(limits=4):
            model = HistGradientBoostingClassifier(**old["hazard"].get_params()).fit(x,labels)
        options[arm] = dict(**settings,signed=signed,legacy_cap=rc["age_cap"],hazard=model)
        census[arm] = dict(transitions=len(x), departed=int(labels.sum()), lower_bounds=int(x[:,-1].sum()),
                           after_cap21=int(np.count_nonzero(x[:,3]>np.log(22.))), seconds=perf_counter()-start)
    with MODEL.open("xb") as f:
        previous.joblib.dump(options,f,compress=3)
    write(FIT,dict(config=digest(CONFIG),model=digest(MODEL),train=digest(previous.TRAIN),sites=len(items),
                   blocks=len(blocks),census=census,wall_s=perf_counter()-tick))


def load_models():
    old = previous.joblib.load(previous.MODEL)
    fitted = previous.joblib.load(MODEL)
    return {a:fitted[a]|{k:old[k] for k in ("destination","emission")} for a in ARMS}


def forecast_group(job):
    cfg, rows, models, bridge = job
    tick = perf_counter()
    pending = [(r,a,r["layouts"][a]) for r in rows for a in LAYOUTS]
    history, static, family = (np.asarray([role[k] for _,_,role in pending]) for k in ("history","static","family"))
    output = {parent.key(r):dict(**{k:r[k] for k in matrix.IDENTITY},initial_basin=r["initial_basin"],
                  layouts={a:{m:[] for m in ARMS} for a in LAYOUTS}) for r in rows}
    replays = 0
    for seed in cfg["seeds"]:
        draws = np.asarray([previous.earlier.phase_draws((r["system"],r["replica"],r["origin"]),seed,
                   cfg["draws"],cfg["horizon"])[0] for r,_,_ in pending])
        for a in ARMS:
            paths = memory.sample_paths(models[a],history,static,family,draws)
            per_role = {}
            for path,(row,layout,role) in zip(paths,pending,strict=True):
                identity = row["origin"],role["program"]
                raw = sha256(path.tobytes()).hexdigest()
                if identity in per_role:
                    if per_role[identity]!=raw:
                        raise ValueError("residence trajectories changed under task identity exchange")
                    replays += 1
                per_role[identity] = raw
                angles = path
                if not role["direct"]:
                    indices = (np.asarray(row["bridge_u"][str(seed)])*len(bridge["residual"])).astype(int)
                    angles = bridge_angles("torsion",path,role["reference"],row["target_reference"],bridge,indices)
                output[parent.key(row)]["layouts"][layout][a].append(dict(
                    cdf=previous.physical.forecast_cdf(angles,row["initial_basin"]).tolist(),
                    physical=previous.physical.path_summary(angles),physical_sha=raw,
                    readout_sha=sha256(angles.tobytes()).hexdigest()))
    return list(output.values()),replays,perf_counter()-tick


def replay(cfg,workers):
    artifact.committed(FIT,MODEL,previous.PREFIX)
    seal = base.read(FIT)
    if (seal["config"],seal["model"],seal["train"]) != (digest(CONFIG),digest(MODEL),digest(previous.TRAIN)):
        raise ValueError("frozen residence hazards differ from their trained checkpoint")
    models = load_models()
    bridge = base.read(parent.DEST/"fit.json")["readouts"]["torsion"]
    groups = defaultdict(list)
    for row in readz(previous.PREFIX)["rows"]:
        groups[row["system"],row["replica"]].append(row)
    tick = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(forecast_group,((cfg["rollout"],g,models,bridge) for g in groups.values())))
    rows = [r for bundle,_,_ in results for r in bundle]
    if len(rows)!=2961 or len({parent.key(r) for r in rows})!=2961:
        raise ValueError("T03 residence experiment changed the original risk windows")
    return rows, sum(m for _,m,_ in results), perf_counter()-tick, sum(t for _,_,t in results)


def forecast(workers):
    cfg = registered()
    rows,same,wall,worker = replay(cfg,workers)
    artifact.seal(PRED,dict(config=digest(CONFIG),model=digest(MODEL),prefix=digest(previous.PREFIX),rows=rows,
                           task_identity_replays=same,wall_s=wall,worker_s=worker))


def checked():
    artifact.committed(PRED,FIT,MODEL)
    p = readz(PRED)
    if (p["config"],p["model"],p["prefix"]) != tuple(digest(f) for f in (CONFIG,MODEL,previous.PREFIX)):
        raise ValueError("residence forecasts changed after sealing")
    return p


def records(forecast):
    before = {parent.key(r):r for r in readz(previous.RAW)}
    out = []
    for row in forecast["rows"]:
        std = before.pop(parent.key(row))
        cells = {l:{a:std["scores"][l][a] for a in ARCHIVE} for l in LAYOUTS}
        for layout, arms in row["layouts"].items():
            cells[layout].update({a:previous.earlier.score_band_cdf(p,std["onset"]) for a,p in arms.items()})
        out.append(dict(**{k:row[k] for k in matrix.IDENTITY},onset=std["onset"],scores=cells,
                        representation_delta=std["representation_delta"],truth=std["truth"]))
    if before:
        raise ValueError("new residence predictions exclude original T03 risk windows")
    return out


def summarize(cfg, rows):
    rc, result = cfg["rollout"], {}
    settings = rc["criteria"]
    for track,ct in rc["tracks"].items():
        group = [r for r in rows if r["track"]==track]

        def reduce(f):
            return artifact.support.equal_clusters((r["cluster"],f(r)) for r in group)

        boot = np.random.default_rng(settings["bootstrap_seed"]).integers(ct,size=(settings["bootstrap_draws"],ct))
        direct,swap = LAYOUTS
        records = (*ARCHIVE,*ARMS)
        bands = ("all","early","late","prob05","prob49","core","step")
        means = {l:{a:{b:reduce(lambda r:np.mean(r["scores"][l][a][b])) for b in bands} for a in records} for l in LAYOUTS}
        ranks = {a:means[direct][a]["all"]-means[swap][a]["all"] for a in records}
        references = {"ar_var":ranks["ar_var"],"representation":reduce(lambda r:r["representation_delta"])}
        reference = {b:reduce(lambda r:r["truth"][b]) for b in ("prob05","prob49","core","step","var21")}

        def interval(v):
            return dict(delta=float(v.mean()),ci95=np.quantile(v[boot].mean(1),[.025,.975]).tolist())

        ranking = {}
        cut = settings["material_brier"]
        for a,x in ranks.items():
            ranking[a] = {}
            for k,y in references.items():
                material = abs(y)>=cut
                resolved = material&(abs(x)>=cut)
                ranking[a][k] = dict(material=int(material.sum()),resolved=int(resolved.sum()),
                    reversed=int((resolved&(x*y<0)).sum()),unresolved=int((material&~resolved).sum()))
        comparisons = {(a,b) for a in ARMS for b in ("dwell","dwell_frozen_activity")}
        comparisons |= {("signed71","cap71"),("signed71","signed21")}
        m = means[direct]
        result[track] = dict(clusters=ct,windows=len(group),events=sum(r["onset"] is not None for r in group),
            observed={k:float(v.mean()) for k,v in reference.items()},
            direct={a:{b:float(v.mean()) for b,v in q.items()} for a,q in m.items()},
            swap={a:float(v["all"].mean()) for a,v in means[swap].items()},
            rank=ranking,direct_minus_swap={a:interval(x) for a,x in ranks.items()},
            contrasts={f"{a}-{b}":{metric:interval(m[a][metric]-m[b][metric]) for metric in ("all","late","prob49","core")}
                       for a,b in sorted(comparisons)})
    return result


def score():
    cfg, pred = registered(), checked()
    tick = perf_counter()
    raw = records(pred)
    artifact.seal(RAW,raw)
    write(SUMMARY,dict(tracks=summarize(cfg,raw),forecast=digest(PRED),scores=digest(RAW),wall_s=perf_counter()-tick))


def native_hazard(cfg,pred):
    """Condition on true post-origin coordinates only after forecasting is sealed."""
    if digest(TRUTH)!=cfg["truth_sha"]:
        raise ValueError("original T03 reference future changed")
    tick = perf_counter()
    rc = cfg["rollout"]
    roster = readz(previous.PREFIX)["rows"]
    native = {parent.key(r):r for r in readz(TRUTH)["rows"]}
    if set(native)!={parent.key(r) for r in roster} or set(native)!={parent.key(r) for r in pred["rows"]}:
        raise ValueError("native hazard diagnostic changed the roster")
    history,static,families = (np.asarray([r["layouts"][LAYOUTS[0]][k] for r in roster])
                              for k in ("history","static","family"))
    future = np.asarray([native[parent.key(r)]["future_rad"] for r in roster])
    models = load_models()
    models["dwell"] = previous.joblib.load(previous.MODEL)
    states = {a:memory.initialize(history,age_cap=m["age_cap"],decay=m["decay"],signed=m.get("signed",False))
              for a,m in models.items()}
    names = ("all","core_censored21","core_exact21plus","core_younger","gap")
    groups = np.asarray([r["cluster"] for r in roster])
    track_masks = {t:np.asarray([r["track"]==t for r in roster]) for t in rc["tracks"]}
    accum = defaultdict(lambda:np.zeros(2+2*len(models)))
    for truth in future.T:
        z = states["signed71"]
        region = phase.physical_states(z[:,0])
        changed = region!=phase.physical_states(truth)
        core = region!=phase.GAP
        flags = (np.ones_like(changed),core&(z[:,1]<=-21),core&(z[:,1]>=21),
                 core&(abs(z[:,1])<21),~core)
        out = [np.ones_like(changed),changed]
        for a,m in models.items():
            x, old = memory.history_features(states[a],static,families,legacy_cap=rc["age_cap"])
            p = m["hazard"].predict_proba(x if a!="dwell" else old)[:,1]
            out.extend((p,np.square(p-changed)))
            states[a] = memory.advance(states[a],truth,age_cap=m["age_cap"],decay=m["decay"])
        grid = np.column_stack(out)
        for track,match in track_masks.items():
            for name,keep in zip(names,flags,strict=True):
                selected = match&keep
                for group in np.unique(groups[selected]):
                    accum[track,name,group] += grid[selected&(groups==group)].sum(0)
    plotted = {}
    for track in rc["tracks"]:
        plotted[track] = {}
        for name in names:
            y = np.array([v for (t,k,_),v in accum.items() if t==track and k==name])
            if not len(y):
                continue
            scores = (y[:,1:]/y[:,:1]).mean(0)
            plotted[track][name] = dict(physical_transitions=int(y[:,0].sum()),clusters=len(y),actual=float(scores[0]),
                models={a:dict(mean=float(scores[1+2*i]),brier=float(scores[2+2*i])) for i,a in enumerate(models)})
    return dict(tracks=plotted,physical_transitions=int(future.size),wall_s=perf_counter()-tick,forecast=digest(PRED))


def diagnostic():
    cfg,pred = registered(),checked()
    write(DIAGNOSTIC,native_hazard(cfg,pred))


def verify(workers):
    cfg,pred = registered(),checked()
    artifact.committed(RAW,SUMMARY,DIAGNOSTIC)
    paths,same,_,_ = replay(cfg,workers)
    if paths!=pred["rows"] or same!=pred["task_identity_replays"]:
        raise ValueError("residence free rollout did not replay exactly")
    raw = records(pred)
    if raw!=readz(RAW) or summarize(cfg,raw)!=base.read(SUMMARY)["tracks"]:
        raise ValueError("residence task scores or rank intervals did not replay exactly")
    diag = native_hazard(cfg,pred)
    if diag["tracks"] != base.read(DIAGNOSTIC)["tracks"]:
        raise ValueError("teacher-forced residence diagnostics did not replay")
    write(AUDIT,dict(exact=True,windows=len(raw),task_identity_replays=same,
                     paths=len(raw)*len(ARMS)*len(LAYOUTS)*len(cfg["rollout"]["seeds"]),
                     native_physical_transitions=diag["physical_transitions"]))


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","fit","forecast","score","diagnostic","verify"))
    parser.add_argument("--workers",type=int,default=16)
    options = parser.parse_args()
    if options.stage in ("forecast","verify"):
        {"forecast":forecast,"verify":verify}[options.stage](options.workers)
    else:
        {"freeze":freeze,"fit":fit,"score":score,"diagnostic":diagnostic}[options.stage]()
