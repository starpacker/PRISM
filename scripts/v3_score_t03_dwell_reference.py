"""Build a matched-information representation critic for both frozen T03 layouts."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from prism.v2.operators import execute
from prism.v3 import t03_critics as original_probe
from prism.v3 import t03_dwell_reference as probe
from scripts import v3_audit_t03_rank_concordance as rank
from scripts import v3_score_t03_censored_dwell as comparison


parent = comparison.previous
base, matrix, artifact = parent.base, parent.matrix, parent.artifact
readz, digest, write = parent.READZ, parent.DIGEST, parent.WRITE
DEST = comparison.DEST.with_name("atlas_v3_t03_dwell_reference_v1")
CONFIG, TRAIN, FIT, PRED, RAW, SUMMARY, AUDIT = (DEST/n for n in (
    "config.json","training_layouts.json.gz","fit.json","forecasts.json.gz","scores.json.gz","summary.json","audit.json"))
LAYOUTS = comparison.LAYOUTS
WIDTHS = ("static","H3","state","H21")
HEADS = ("multinomial","hazard")
ROLLOUT = ("dwell","signed21","signed71","ar_var")


def support_parity(rows):
    roles = {}
    for row in rows:
        case = (row["system"],row["replica"])
        layout = row["layouts"][LAYOUTS[0]]
        signature = {k:layout[k] for k in ("support","static","family","reference")}
        recorded = roles.setdefault(case,{})
        if row["query"] in recorded and recorded[row["query"]]!=signature:
            raise ValueError("a direct T03 physical support changed within a replica")
        recorded[row["query"]] = signature
    for row in rows:
        case = (row["system"],row["replica"])
        wrong = row["layouts"][LAYOUTS[1]]
        signature = {k:wrong[k] for k in ("support","static","family","reference")}
        others = [v for key,v in roles[case].items() if key!=row["query"]]
        if len(others)!=1 or others[0]!=signature:
            raise ValueError("matched representation requires the other registered site's exact physical support")
    return len(roles),len(rows)


def freeze():
    cfg = comparison.registered()
    earlier = parent.registered()[0]
    samples = readz(parent.PREFIX)["rows"]
    if support_parity(samples)!=(111,2961):
        raise ValueError("same-support representation roster differs from the archived rollout")
    paths = (Path(__file__),Path(probe.__file__),Path(original_probe.__file__),Path(rank.__file__),
             Path("prism/v3/angular_censor.py"),Path(parent.__file__),Path(parent.earlier.__file__),
             Path(parent.earlier.angular.__file__),parent.CONFIG,parent.TRAIN,parent.PREFIX,comparison.CONFIG,
             comparison.PRED,comparison.RAW,comparison.SUMMARY)
    settings = cfg["rollout"]
    write(CONFIG,dict(commit=artifact.support.git("rev-parse","HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in paths},
        r1_clusters=earlier["r1_clusters"],layout_roles=LAYOUTS,heads=HEADS,widths=WIDTHS,rollout_refs=ROLLOUT,
        history=settings["history"],leads=settings["horizon"]-1,decay=settings["decay"],age_cap=settings["age_cap"],
        stride_ns=settings["stride_ns"],criteria=settings["criteria"],tracks=settings["tracks"],
        persistent_bytes=dict(static=0,H3=24,state=24,H21=168),
        hazard_settings=dict(max_iter=70,max_leaf_nodes=15,learning_rate=.10,min_samples_leaf=80,
                             l2_regularization=5.,early_stopping=False,random_state=20261128),
        input="R1 uses the two exact physical queries in the registered 21+50-frame training blocks. Match each "
              "target to itself and to the other target's ordered four-atom chi1 support. "
              "All development swapped mappings show exact static and atom address parity with that other site. "
              "All heads receive frozen source physical statics, target reference angle and target prefix basin. "
              "24-byte state is angle, signed dwell and angle activity from the same 21 observations as rollout. "
              "For H3 and H21 only raw angles replace this state. The virtual sin/cos columns are temporary.",
        estimand="Independent representation forecasting: either the old regularized multinomial estimator, or a "
                 "pooled tree hazard on still-at-risk leads 1–49; omitted events contribute censored likelihood. "
                 "Fit each layout and input arm on the same R1 samples. No tuning on development. Score original "
                 "49-lead Brier on the independent, previously exposed 51/30/30 tracks. Diagnose reference conflicts "
                 "at unchanged 0.01 margin and 10% per-reference reversal criterion. Preserve original gate."))


def registered():
    cfg = base.read(CONFIG)
    if any(digest(Path(p))!=h for p,h in cfg["sources"].items()):
        raise ValueError("T03 matched reference registration changed")
    return cfg


def prospective_training(job):
    cfg,case,archive = job
    tick = perf_counter()
    if (case["track"],case["replica"],case["cluster"]) != ("train",1,archive["cluster"]):
        raise ValueError("T03 matched probe attempted to train on an unregistered replica")
    reference = matrix.static_structure(case)
    queries = matrix.tasks(parent.earlier.angular.native_queries(parent.earlier.deploy.source_root(),case))
    if len(queries)!=2:
        raise ValueError("T03 address control requires two original target sites")
    indexed = {tuple(r["atoms"]):r for r in archive["mapped"]}
    sites = []
    for task in queries:
        ref = float(execute(task.observable,reference)[0])
        atoms,family,features = parent.earlier.node_context(task.observable,reference,ref)
        row = indexed[atoms]
        if row["family"]!=family or row["static"]!=features.tolist():
            raise ValueError("R1 physical archive does not match the named target and static context")
        sites.append(dict(task=task.id,target_reference=ref,source=row))
    n = {len(s["source"]["blocks"]) for s in sites}
    if len(n)!=1:
        raise ValueError("T03 targets did not use the same original origin grid in R1")
    h, horizon = cfg["history"], cfg["leads"]+1
    records = []
    for t,s in enumerate(sites):
        for window,(target,alt) in enumerate(zip(s["source"]["blocks"],sites[1-t]["source"]["blocks"],strict=True)):
            if len(target)!=h+horizon or len(alt)!=len(target):
                raise ValueError("original T03 training block is incomplete")
            basin = parent.earlier.angular.initial_basin(target[:h])
            if basin is None:
                continue
            hits = np.flatnonzero(parent.earlier.angular.onsets(np.asarray(target[h:]),basin))
            onset = int(hits[0])+1 if len(hits) else horizon
            source = [s["source"],sites[1-t]["source"]]
            arms = {a:dict(history=seq[:h],static=row["static"],support=row["atoms"])
                    for a,seq,row in zip(LAYOUTS,(target,alt),source,strict=True)}
            records.append(dict(cluster=case["cluster"],system=case["system"],replica=1,track="train",
                query=s["task"],origin=h-1+window*(h+horizon),initial_basin=basin,target_reference=s["target_reference"],
                onset=onset,layouts=arms))
    return records,perf_counter()-tick


def collect(workers):
    cfg = registered()
    artifact.committed(CONFIG,parent.TRAIN)
    _, roster, _ = parent.registered()
    archives = {r["cluster"]:r for r in readz(parent.TRAIN)["rows"]}
    if {c["cluster"] for c in roster["train"]} != set(cfg["r1_clusters"]) or set(archives)!=set(cfg["r1_clusters"]):
        raise ValueError("T03 matched reference does not use the registered R1 split")
    tick = perf_counter()
    jobs = ((cfg,c,archives[c["cluster"]]) for c in roster["train"])
    packed = artifact.support.parallel(prospective_training,jobs,workers)
    rows = [r for bundle,_ in packed for r in bundle]
    if len(rows)!=3226 or len({parent.parent.key(r) for r in rows})!=3226 or sum(r["onset"]<=cfg["leads"] for r in rows)!=1035:
        raise ValueError("T03 R1 risk windows and labels must equal the original representation roster")
    artifact.seal(TRAIN,dict(config=digest(CONFIG),rows=rows,wall_s=perf_counter()-tick,worker_s=sum(s for _,s in packed)))


def features(cfg, rows, role):
    states = [r["layouts"][role] for r in rows]
    return probe.observation_features([r["history"] for r in states],static=[r["static"] for r in states],
        target_reference=[r["target_reference"] for r in rows],basin=[r["initial_basin"] for r in rows],
        age_cap=cfg["age_cap"],decay=cfg["decay"])


def fit_cell(args):
    cfg,role,width,x,y = args
    tick = perf_counter()
    logistic = original_probe.fit_probe(x,y)
    at_risk,event = probe.discrete_at_risk(x,y,last_identifiable=cfg["leads"])
    hazard = HistGradientBoostingClassifier(**cfg["hazard_settings"]).fit(at_risk,event)
    path = DEST/f"{role}_{width}.joblib"
    with path.open("xb") as f:
        parent.joblib.dump(dict(multinomial=logistic,hazard=hazard),f,compress=3)
    return dict(layout=role,width=width,path=str(path),sha=digest(path),onset_rows=len(x),pooled_lead_rows=len(at_risk),
                seconds=perf_counter()-tick)


def fit(workers):
    cfg = registered()
    artifact.committed(TRAIN,CONFIG)
    raw = readz(TRAIN)
    if raw["config"]!=digest(CONFIG):
        raise ValueError("R1 pairs changed after T03 representation registration")
    rows = raw["rows"]
    y = np.asarray([r["onset"] for r in rows])
    cases = [(cfg,a,w,x,y) for a in LAYOUTS for w,x in features(cfg,rows,a).items()]
    tick=perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        snapshots = list(pool.map(fit_cell,cases))
    write(FIT,dict(config=digest(CONFIG),train=digest(TRAIN),models=snapshots,wall_s=perf_counter()-tick,
                   worker_s=sum(m["seconds"] for m in snapshots),workers=workers))


def predictions(cfg):
    archive = base.read(FIT)
    artifact.committed(FIT,parent.PREFIX,*(Path(f["path"]) for f in archive["models"]))
    if archive["config"]!=digest(CONFIG) or archive["train"]!=digest(TRAIN):
        raise ValueError("matched representation fit or training source changed")
    rows = readz(parent.PREFIX)["rows"]
    if support_parity(rows)!=(111,2961):
        raise ValueError("lost T03 layout parity while forecasting")
    vectors = {a:features(cfg,rows,a) for a in LAYOUTS}
    output = {a:{} for a in LAYOUTS}
    for f in archive["models"]:
        if digest(Path(f["path"]))!=f["sha"]:
            raise ValueError("a frozen representation snapshot changed")
        model = parent.joblib.load(f["path"])
        a,w = f["layout"],f["width"]
        x = vectors[a][w]
        p = original_probe.predict_probe(model["multinomial"],x)
        q = probe.hazard_cdf(model["hazard"],x,last_identifiable=cfg["leads"])
        for head,risk in zip(HEADS,(p,q),strict=True):
            if risk.shape!=(2961,cfg["leads"]) or np.any(np.diff(risk,axis=-1)<-1e-12) or not np.isfinite(risk).all():
                raise ValueError("T03 representation produced an invalid CDF")
            output[a][f"{head}/{w}"] = risk.tolist()
    keys = [{k:r[k] for k in matrix.IDENTITY} for r in rows]
    return keys,output


def forecast():
    cfg = registered()
    tick = perf_counter()
    keys,output = predictions(cfg)
    artifact.seal(PRED,dict(config=digest(CONFIG),fit=digest(FIT),keys=keys,cdf=output,wall_s=perf_counter()-tick))


def checked():
    archive = readz(PRED)
    artifact.committed(PRED,FIT)
    if (archive["config"],archive["fit"])!=(digest(CONFIG),digest(FIT)):
        raise ValueError("T03 representation forecasts changed after sealing")
    return archive


def score_rows(cfg,p):
    info = {parent.parent.key(r):r for r in readz(comparison.RAW)}
    result = []
    for i,identity in enumerate(p["keys"]):
        old = info.pop(parent.parent.key(identity))
        event = old["onset"]
        y = np.arange(1,cfg["leads"]+1)>=(event if event is not None else cfg["leads"]+1)
        arms = {a:{v:float(np.square(np.asarray(s[i])-y).mean()) for v,s in r.items()} for a,r in p["cdf"].items()}
        roll = {a:{m:float(np.mean(old["scores"][a][m]["all"])) for m in ROLLOUT} for a in LAYOUTS}
        result.append(dict(**identity,onset=event,representation=arms,rollout=roll,
                       legacy_representation_delta=old["representation_delta"]))
    if info or len(result)!=2961:
        raise ValueError("matched representation lost an original evaluation window")
    return result


def summarize(cfg,rows):
    output={}
    threshold=cfg["criteria"]["material_brier"]
    max_reversal=cfg["criteria"]["rank_reversal_max"]
    direct,swap=LAYOUTS
    modes=tuple(f"{h}/{w}" for h in HEADS for w in WIDTHS)
    for track,clusters in cfg["tracks"].items():
        here=[r for r in rows if r["track"]==track]

        def by_group(f):
            return artifact.support.equal_clusters((r["cluster"],f(r)) for r in here)

        def paired(delta):
            return dict(delta=float(delta.mean()),ci95=np.quantile(delta[boot].mean(1),[.025,.975]).tolist())

        boot=np.random.default_rng(cfg["criteria"]["bootstrap_seed"]).integers(clusters,
             size=(cfg["criteria"]["bootstrap_draws"],clusters))
        v={a:{m:by_group(lambda r:r["representation"][a][m]) for m in modes} for a in LAYOUTS}
        contrasts={a:{h:{w:paired(v[a][h+"/state"]-v[a][h+"/"+w]) for w in WIDTHS if w!="state"}
                        for h in HEADS} for a in LAYOUTS}
        rep={h:v[direct][h+"/state"]-v[swap][h+"/state"] for h in HEADS}
        roll={m:by_group(lambda r:r["rollout"][direct][m]-r["rollout"][swap][m]) for m in ROLLOUT}
        legacy=by_group(lambda r:r["legacy_representation_delta"])
        refs={"legacy_probe":legacy,"AR_VAR":roll["ar_var"],**rep}

        def compare(margin,ref):
            reference=abs(ref)>=threshold
            resolved=reference&(abs(margin)>=threshold)
            return dict(material=int(reference.sum()),resolved=int(resolved.sum()),
                        reversed=int((resolved&(margin*ref<0)).sum()),unresolved=int((reference&~resolved).sum()))

        pairs={}
        for left,right in (("AR_VAR","legacy_probe"),("AR_VAR","multinomial"),("AR_VAR","hazard"),("multinomial","hazard")):
            a,b=refs[left],refs[right]
            a_ok,b_ok=abs(a)>=threshold, abs(b)>=threshold
            both=a_ok&b_ok
            conflicts=int((both&(a*b<0)).sum())
            pairs[f"{left}/{right}"]=dict(both=int(both.sum()),opposite=conflicts,left_material=int(a_ok.sum()),
                right_material=int(b_ok.sum()),**rank.conflict_bound(int(a_ok.sum()),int(b_ok.sum()),conflicts,max_reversal))
        output[track]=dict(clusters=clusters,windows=len(here),events=sum(r["onset"] is not None for r in here),
            means={a:{m:float(y.mean()) for m,y in q.items()} for a,q in v.items()},
            matched_state_vs_inputs=contrasts,matched_state_minus_swapped={k:paired(v) for k,v in rep.items()},
            reference_pairs=pairs,rank={m:{ref:compare(pred,y) for ref,y in refs.items()} for m,pred in roll.items()})
    return output


def score():
    cfg,p=registered(),checked()
    tick=perf_counter()
    rows=score_rows(cfg,p)
    artifact.seal(RAW,rows)
    write(SUMMARY,dict(tracks=summarize(cfg,rows),forecast=digest(PRED),scores=digest(RAW),wall_s=perf_counter()-tick))


def verify():
    cfg,p=registered(),checked()
    artifact.committed(RAW,SUMMARY)
    keys,values=predictions(cfg)
    rows=score_rows(cfg,p)
    if p["keys"]!=keys or p["cdf"]!=values or readz(RAW)!=rows or base.read(SUMMARY)["tracks"]!=summarize(cfg,rows):
        raise ValueError("matched representation CDFs or scores failed exact replay")
    write(AUDIT,dict(exact=True,windows=len(rows),model_cells=len(WIDTHS)*len(LAYOUTS)*len(HEADS),
                     conditional_cdfs=len(rows)*len(WIDTHS)*len(LAYOUTS)*len(HEADS),physical_role_parity=2961))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","train","fit","forecast","score","verify"))
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    if args.stage in ("train","fit"):
        {"train":collect,"fit":fit}[args.stage](args.workers)
    else:
        {"freeze":freeze,"forecast":forecast,"score":score,"verify":verify}[args.stage]()
