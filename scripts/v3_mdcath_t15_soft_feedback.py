"""T15 soft subgroup dynamics and independent conditional predictions."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import h5py
import joblib
import numpy as np
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingRegressor

from prism import data
from prism.v3 import t15_soft_feedback as aux
from scripts import v3_mdcath_t15_context_dynamics as parent


old, io, direct = parent.old, parent.io, parent.direct
DEST = old.DEST.with_name("mdcath_v3_t15_soft_feedback_v1")
CONFIG, SOURCE, PREFIX, FIT, CAL, PRED, RAW, SUMMARY, AUDIT = (DEST / n for n in (
    "config.json", "train.json.gz", "prefix.json.gz", "fit.joblib", "calibration.json", "forecasts.json.gz",
    "scores.json.gz", "summary.json", "audit.json"))
AREAS = old.contact.ROLES
ROLES = ("time", *AREAS)
REP = tuple(f"{a}/{b}" for a in AREAS for b in ("hard", "soft"))
PATHS = ("anchor", *ROLES, "time_tuned", "selected")


def freeze():
    origin = parent.config()
    genes = (Path(__file__), Path(aux.__file__), parent.CONFIG, parent.CAL, parent.FIT, parent.PRED, parent.RAW,
             old.CONFIG, old.TRAIN, old.PREFIX, direct.STATIC, direct.CONFIG)
    keys = ("temperatures", "origins", "primary_origin", "observed", "draws", "seeds", "horizon", "leads",
            "bootstrap_draws", "bootstrap_seed", "recursions", "fit_clusters", "calibration_clusters",
            "minimum_relative_gain", "direct_model", "quantiles")
    io.WRITE(CONFIG, dict(**{k: origin[k] for k in keys}, commit=io.support.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): io.DIGEST(p) for p in genes}, softness_nm=.05,
        anchor_bytes=20, feedback_bytes=36, gains=[0., .5, 1.], areas=AREAS, paths=PATHS, rep=REP,
        contract="Keep the original fixed C-alpha contact graph and the exact frozen physical-clock joint arm. "
                 "Co-generate mean sigmoid contacts on the three existing hard subgroup addresses, including "
                 "the disjoint length-matched control. Maintain integer target and per-path feasibility bounds "
                 "for subgroup soft occupancy. Keep two float64 variables beyond the clock anchor, matching "
                 "the time branch's two count-increment moments. Zero feedback still generates the auxiliary "
                 "and must replay the anchored target path. Fit on the original 128 groups. Select strengths "
                 "only in 32 separate groups by original cohort mean physical CRPS at 1/4/8/16 ns. "
                 "Freeze the fixed dynamic roles, a tuned time group and a full-menu comparison.",
        representation="Direct quantile heads use identical compact time state, shared clock and static geometry, "
                       "and all three exact hard subgroup history values. The augmented arm additionally sees "
                       "the soft group's current value and causal EMA, with the same resident subset. Original "
                       "16 ns endpoint CRPS and original start 2 are primary. Other origins and earlier physical "
                       "leads are diagnostics. Leave historical test and final confirmation sealed."))


def config():
    c = json.loads(CONFIG.read_bytes())
    if any(io.DIGEST(Path(p)) != h for p, h in c["sources"].items()):
        raise ValueError("T15 soft-contact provenance changed")
    return c


def project_one(job):
    c, (_, stage, track, info, reps, path, size, stamp) = job
    start = perf_counter()
    atoms = np.asarray(info["backbone"])[:, 1]
    origin = np.asarray(c["origins"])
    if stage == "train":
        take = np.arange(101)
    elif stage == "prefix":
        grids = origin[:, None] + np.arange(1-c["observed"], 1)
        take = np.unique(np.r_[0, grids.ravel()])
    else:
        grids = origin[:, None] + np.asarray(c["leads"])
        take = np.unique(np.r_[0, grids.ravel()])
    rows = []
    with h5py.File(path, "r") as file:
        data_ = data.md_group(file)
        for t in c["temperatures"]:
            for r in reps:
                coords = data_[str(t)][str(r)]["coords"]
                if coords.attrs["unit"] != "Angstrom" or (stage != "train" and len(coords) <= take[-1]):
                    raise ValueError("native T15 soft-contact grid changed")
                ca = coords[take[take < len(coords)]].astype(np.float32)[:, atoms] * .1
                edges, lengths = old.contact.native_edges(ca[0])
                groups = old.contact.subgroups(edges, lengths)
                dist = np.linalg.norm(ca[:, edges[:, 0]] - ca[:, edges[:, 1]], axis=-1)
                contact = dist < .8
                total = contact.sum(axis=1)
                soft = expit((.8 - dist.astype(float))/c["softness_nm"])
                selected = {a: soft[:, j].mean(1) for a, j in groups.items()}
                lower, upper = aux.bounds(total, len(edges), len(groups[AREAS[0]]))
                if any(np.any((s < lower) | (s > upper)) for s in selected.values()):
                    raise ValueError("native mean soft contact exceeds its physical counting support")
                ref = [float(selected[a][0]) for a in AREAS]
                select = np.arange(len(ca)) if stage == "train" else np.searchsorted(take, grids)
                rows.append(dict(track=track, system=info["system"], cluster=info["cluster"], temperature=t, replica=r,
                    size=size, mtime=stamp, graph=sha256(edges.tobytes()).hexdigest(), n=len(edges), ref=ref,
                    total=total[select].tolist(), hard={a: contact[:, j].sum(1)[select].tolist() for a,j in groups.items()},
                    soft={a: v[select].tolist() for a, v in selected.items()}))
    stat = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (size, stamp):
        raise ValueError("T15 source changed during soft geometry projection")
    return rows, perf_counter()-start


def collect(c, stage, workers):
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(project_one, ((c, job) for job in old.jobs(old.config(), stage))))
    rows = [r for group, _ in results for r in group]
    if stage != "future":
        checks = {old.identity(r): r for r in io.READZ(old.TRAIN if stage == "train" else old.PREFIX)["rows"]}
        for r in rows:
            p = checks.pop(old.identity(r))
            if (r["graph"], r["n"], r["total"], r["hard"], r["size"], r["mtime"]) != (
                p["target_sha256"], p["capacity"], p["total"], p["groups"], p["source_size"], p["source_mtime_ns"]):
                raise ValueError("T15 projected soft geometry changed native hard contact counts or support")
        if checks:
            raise ValueError("soft projection failed to retain every registered trajectory")
    return rows, perf_counter()-start, sum(t for _, t in results)


def project(workers):
    c = config()
    io.committed(CONFIG)
    for stage, dest in (("train", SOURCE), ("prefix", PREFIX)):
        rows, wall, worker = collect(c, stage, workers)
        io.seal(dest, dict(config=io.DIGEST(CONFIG), rows=rows, wall_s=wall, worker_s=worker))
        print(stage, len(rows), flush=True)


def noise(c, r, origins, seed):
    return np.stack([parent.noise_for(c, r, origins, s) for s in (seed, seed+1741)], axis=-1)


def paths(fitted, stat, row, origins, rg, support, arm, strength, random):
    n = row["n"]
    return aux.rollout(fitted["base"], fitted["anchor"], fitted["residual"][arm], rg,
           None if arm == "time" else support[arm], n, n//4, np.asarray(stat[1:]), origins, random, strength)


def calibrate(c, trained, statics, records):
    options = [("boundary", 0.), *[(a, v) for a in ROLES for v in c["gains"] if v > 0.]]
    result = defaultdict(list)
    leads = np.asarray(c["leads"])
    for r in records:
        total = np.asarray(r["total"])
        origin = np.asarray([o for o in c["origins"] if o+c["horizon"] < len(total)])
        past = origin[:, None]+np.arange(1-c["observed"], 1)
        truth = total[origin[:, None]+leads] / r["n"]
        side = {a: np.asarray(r["soft"][a])[past] for a in AREAS}
        draws = [noise(c,r,origin,s) for s in c["seeds"]]
        static = statics[old.identity(r)]
        risk = []
        for a, power in options:
            sim = [paths(trained, static, r, origin, total[past], side, a, power, draw)[0] for draw in draws]
            ends = np.take(np.stack(sim, axis=1), leads-1, axis=-1).transpose(0, 1, 3, 2) / r["n"]
            risk.append(old.crps(ends, truth[:, None, :, None]).mean(axis=(0, 1)))
        result[r["cluster"]].append(risk)
    values = np.mean([np.mean(v, axis=0) for v in result.values()], axis=0)
    selected = int(values.mean(1).argmin())
    best_time = min((i for i, (a, z) in enumerate(options) if a == "time" or z == 0.), key=lambda i: values[i].mean())
    return dict(choice=selected, tuned_time=best_time, candidates=[dict(arm=a, strength=s, risk=m.tolist())
        for (a, s), m in zip(options, values, strict=True)])


def probe_input(c, row, stat, *, training):
    q = np.asarray(row["total"])
    weights = np.exp2(-np.arange(c["observed"]-1, -1, -1)/3.)
    weights /= weights.sum()
    if training:
        origin = np.arange(2, len(q)-c["horizon"], 3)
        index = origin[:, None] + np.arange(1-c["observed"], 1)
        target = (q[origin+c["horizon"]]/row["n"]).astype(np.float32)
        total = q[index]
    else:
        origin, target, total, index = np.asarray(c["origins"]), None, q, slice(None)
    shared = np.column_stack((np.broadcast_to([*stat, *row["ref"]], (len(origin), len(stat)+len(row["ref"]))),
                              np.log1p(origin)))
    base = direct.rep.features(total, None, row["n"], [7., 3.], shared, "compact")
    features = {}
    for a in AREAS:
        h = np.asarray(row["hard"][a])[index]
        z = aux.soft_logit(np.asarray(row["soft"][a])[index])
        hard = np.column_stack((base, h/(row["n"]//4)))
        features[f"{a}/hard"] = hard
        features[f"{a}/soft"] = np.column_stack((hard, z[:, -1], z @ weights))
    return features, target


def fit_temperature(job):
    c, t, records, stat, anchor = job
    start = perf_counter()
    fitting = [r for r in records if r["temperature"]==t and r["cluster"] in c["fit_clusters"]]
    control = [r for r in records if r["temperature"]==t and r["cluster"] in c["calibration_clusters"]]
    if {r["cluster"] for r in fitting} & {r["cluster"] for r in control}:
        raise ValueError("T15 soft fitting and physical calibration overlap")
    learned = {}
    for a in ROLES:
        learn = [(np.asarray(r["total"]), None if a=="time" else np.asarray(r["soft"][a]), r["n"],
                  stat[old.identity(r)][1:]) for r in fitting]
        learned[a] = aux.fit(anchor["baseline"], anchor["physical"]["joint"], learn,
                             c["recursions"], "time" if a=="time" else "space")
    fitted = dict(base=anchor["baseline"], anchor=anchor["physical"]["joint"], residual=learned)
    cal = calibrate(c, fitted, stat, control)
    xx, yy = zip(*(probe_input(c, r, stat[old.identity(r)], training=True) for r in fitting), strict=True)
    y = np.concatenate(yy)
    heads = {}
    for a in REP:
        x = np.concatenate([v[a] for v in xx])
        heads[a] = [HistGradientBoostingRegressor(loss="quantile", quantile=q, **c["direct_model"]).fit(x,y)
                    for q in c["quantiles"]]
    return fitted | {"representation": heads}, dict(temperature=t, fit_windows=len(y), elapsed_s=perf_counter()-start, **cal)


def build(c):
    source = io.READZ(SOURCE)
    stat = direct.archive_static()
    if source["config"] != io.DIGEST(CONFIG):
        raise ValueError("T15 soft-contact training archive provenance changed")
    anchor = joblib.load(parent.FIT)
    lock = json.loads(parent.CAL.read_bytes())["rows"]
    if any(v["choices"][v["selected"]].get("role")!="joint" or v["choices"][v["selected"]]["gains"] != [1.,1.] for v in lock):
        raise ValueError("T15 soft-contact experiment requires the original full joint anchor")
    with ProcessPoolExecutor(max_workers=3) as pool:
        outs = list(pool.map(fit_temperature, ((c,t,source["rows"],stat,anchor[str(t)]) for t in c["temperatures"])))
    return {str(r["temperature"]): m for m,r in outs}, [r for _,r in outs]


def fit():
    c = config()
    io.committed(CONFIG, SOURCE, PREFIX, parent.FIT)
    start = perf_counter()
    m, cal = build(c)
    with FIT.open("xb") as fp:
        joblib.dump(m, fp, compress=3)
    io.WRITE(CAL, dict(config=io.DIGEST(CONFIG), fit=io.DIGEST(FIT), wall_s=perf_counter()-start, rows=cal))


def predict(c, model, calibration):
    parent_paths = {tuple(r["key"]): r for r in io.READZ(parent.PRED)["rows"]}
    origins, leads = np.asarray(c["origins"]), np.asarray(c["leads"])
    statics = direct.archive_static()
    prefix = io.READZ(PREFIX)
    if prefix["config"] != io.DIGEST(CONFIG):
        raise ValueError("T15 soft-contact prefix was rebuilt under a different contract")
    config_by_temp = {r["temperature"]: r for r in calibration}
    out = []
    for r in prefix["rows"]:
        model_ = model[str(r["temperature"])]
        static = statics[old.identity(r)]
        row_cfg = config_by_temp[r["temperature"]]
        options = {"anchor": ("boundary",0.), **{a: (a,1.) for a in ROLES}}
        for name, index in (("time_tuned", "tuned_time"), ("selected", "choice")):
            item = row_cfg["candidates"][row_cfg[index]]
            options[name] = item["arm"], item["strength"]
        q = np.asarray(r["total"])
        s = {a: np.asarray(v) for a, v in r["soft"].items()}
        innovations = [noise(c,r,origins,k) for k in c["seeds"]]
        simulations, means, peer_paths = {}, {}, {}
        for name, (a, z) in options.items():
            sims = [paths(model_, static, r, origins, q, s, a, z, draw) for draw in innovations]
            trajectory, side = (np.stack(v,axis=1) for v in zip(*sims,strict=True))
            simulations[name] = trajectory
            if a in AREAS:
                low, high = aux.bounds(trajectory, r["n"], r["n"]//4)
                if np.any((side < low) | (side > high)):
                    raise ValueError("generated soft T15 contacts violate the count consistency bound")
                means[name] = side.mean(axis=(1,2))[:, leads-1]
                peer_paths[name] = side
        x, _ = probe_input(c,r,static,training=False)
        ends = {a: direct.rep.endpoint_counts(np.column_stack([m.predict(x[a]) for m in h]),
                    np.full(len(origins),r["n"]),c["draws"]) for a,h in model_["representation"].items()}
        for i, origin in enumerate(origins):
            id_ = (*old.identity(r),int(origin))
            prior = parent_paths.pop(id_)
            hashes = {a: sha256(np.ascontiguousarray(v[i]).tobytes()).hexdigest() for a,v in simulations.items()}
            if hashes["anchor"] != prior["hashes"]["chosen"]:
                raise ValueError("zero-feedback soft extension changed the physical clock paths")
            out.append(dict(key=list(id_), n=r["n"], cluster=r["cluster"], selected=list(options["selected"]),
                counts={a: np.take(v[i],leads-1,axis=-1).tolist() for a,v in simulations.items()}, hashes=hashes,
                peer_hashes={a: sha256(np.ascontiguousarray(v[i]).tobytes()).hexdigest() for a,v in peer_paths.items()},
                peer_means={a: v[i].tolist() for a,v in means.items()}, peer_roles={a: options[a][0] for a in means},
                representation={a: v[i].tolist() for a,v in ends.items()}))
    if parent_paths or len(out)!=432:
        raise ValueError("T15 soft feedback changed the risk denominator")
    return sorted(out,key=lambda r:r["key"])


def forecast():
    c = config()
    io.committed(CONFIG,SOURCE,PREFIX,FIT,CAL,parent.PRED)
    cal = json.loads(CAL.read_bytes())
    if (cal["config"],cal["fit"])!=(io.DIGEST(CONFIG),io.DIGEST(FIT)):
        raise ValueError("T15 soft fit or calibration snapshot changed")
    start = perf_counter()
    out = predict(c,joblib.load(FIT),cal["rows"])
    io.seal(PRED,dict(config=io.DIGEST(CONFIG),fit=io.DIGEST(FIT),cal=io.DIGEST(CAL),prefix=io.DIGEST(PREFIX),
                     rows=out,wall_s=perf_counter()-start))


def checked():
    io.committed(CONFIG,FIT,CAL,PREFIX,PRED)
    p = io.READZ(PRED)
    if any(p[k] != io.DIGEST(v) for k,v in (("config",CONFIG),("fit",FIT),("cal",CAL),("prefix",PREFIX))):
        raise ValueError("sealed T15 soft-feedback forecasts changed")
    return p


def scored(c, outputs, workers):
    truth = {old.identity(r):r for r in collect(c,"future",workers)[0]}
    past = {old.identity(r):r for r in io.READZ(PREFIX)["rows"]}
    parent_risks = {tuple(r["key"]):r for r in io.READZ(parent.RAW)}
    out = []
    for r in outputs:
        k = tuple(r["key"])
        ref, p = truth[k[:-1]], past[k[:-1]]
        t = c["origins"].index(k[-1])
        n = r["n"]
        old_result = parent_risks.pop(k)
        if (ref["graph"],ref["size"],ref["mtime"],ref["n"],ref["total"][t])!= (
            p["graph"],p["size"],p["mtime"],n,old_result["counts"]):
            raise ValueError("original T15 soft-contact label or source graph changed")
        y = (np.asarray(ref["total"][t])/n).astype(np.float32)
        risk, bias = {}, {}
        for a,v in r["counts"].items():
            d = np.asarray(v).transpose(0,2,1)/n
            risk[a] = old.crps(d,y[None,:,None]).mean(0).tolist()
            bias[a] = (d.mean(axis=(0,2))-y).tolist()
        if not np.allclose(risk["anchor"],old_result["physical"]["chosen"],atol=1e-12,rtol=0.):
            raise ValueError("neutral soft contact had different original clock risk")
        representation = {a:float(old.crps(np.asarray(x)/n,y[-1])) for a,x in r["representation"].items()}
        observed = {a: v[t] for a,v in ref["soft"].items()}
        soft_err = {a: (np.asarray(pred)-np.asarray(observed[r["peer_roles"][a]])).tolist() for a,pred in r["peer_means"].items()}
        out.append(dict(key=list(k),cluster=r["cluster"],risk=risk,bias=bias,representation=representation,
                        aux_error=soft_err,selected=r["selected"],actual_geometry=observed))
    if parent_risks or len(out)!=432:
        raise ValueError("T15 soft-feedback scoring changed registered window coverage")
    return out


def summarize(c, rows):
    out = {}
    for tr in old.TRACKS:
        for t in (*c["temperatures"],"pooled"):
            for label in ("primary","all"):
                active = [r for r in rows if r["key"][0]==tr and (t=="pooled" or r["key"][2]==t)
                          and (label=="all" or r["key"][-1]==c["primary_origin"])]
                grouped = defaultdict(list)
                modes = (*PATHS,*REP)
                for r in active:
                    grouped[r["cluster"]].append([r["risk"][a][-1] for a in PATHS]+[r["representation"][a] for a in REP])
                samples = np.asarray([np.mean(v,axis=0) for v in grouped.values()])
                mean = dict(zip(modes,samples.mean(0).tolist(),strict=True))
                boot = np.random.default_rng(c["bootstrap_seed"]).integers(len(samples),size=(c["bootstrap_draws"],len(samples)))
                pairs = [(a,b) for a in ("time",*AREAS,"selected") for b in ("anchor","time_tuned")]
                pairs += [("long","swap"),*( (f"{a}/soft",f"{a}/hard") for a in AREAS), ("long/soft","swap/soft")]
                sig = {}
                for a,b in pairs:
                    d = samples[:,modes.index(a)]-samples[:,modes.index(b)]
                    sig[f"{a}-{b}"] = dict(delta=float(d.mean()),gain=float(1.-mean[a]/mean[b]),
                                           ci95=np.quantile(d[boot].mean(1),[.025,.975]).tolist())
                lead = {a: np.mean([np.mean([r["risk"][a] for r in active if r["cluster"]==d],axis=0)
                                     for d in grouped],axis=0).tolist() for a in PATHS}
                peer = {a: np.mean([np.mean([r["aux_error"][a] for r in active if r["cluster"]==d],axis=0)
                                     for d in grouped],axis=0).tolist() for a in ("anchor",*AREAS)}
                out[f"{tr}/{t}/{label}"] = dict(windows=len(active),clusters=len(grouped),mean=mean,contrasts=sig,
                        target_lead_crps=lead,soft_lead_signed_error=peer)
    return out


def score(workers):
    c,p = config(),checked()
    start = perf_counter()
    result = scored(c,p["rows"],workers)
    io.seal(RAW,result)
    s = summarize(c,result)
    io.WRITE(SUMMARY,dict(forecast=io.DIGEST(PRED),raw=io.DIGEST(RAW),results=s,wall_s=perf_counter()-start))
    for tag,d in s.items():
        if tag.endswith("pooled/primary"):
            print(tag,d["mean"],flush=True)


def verify(workers):
    c,p = config(),checked()
    start = perf_counter()
    for stage,path in (("train",SOURCE),("prefix",PREFIX)):
        if collect(c,stage,workers)[0] != io.READZ(path)["rows"]:
            raise ValueError("T15 continuous projection changed on replay")
    refit, calibration = build(c)
    old_cal = json.loads(CAL.read_bytes())["rows"]
    if any(x[k]!=y[k] for x,y in zip(calibration,old_cal,strict=True) for k in x if k!="elapsed_s"):
        raise ValueError("T15 continuous layout calibration changed")
    for model in (refit,joblib.load(FIT)):
        if predict(c,model,calibration) != p["rows"]:
            raise ValueError("sealed T15 soft generator or probe differs on replay")
    result = scored(c,p["rows"],workers)
    if result!=io.READZ(RAW) or summarize(c,result)!=json.loads(SUMMARY.read_bytes())["results"]:
        raise ValueError("T15 independently scored outcomes differ on replay")
    io.WRITE(AUDIT,dict(exact=True,windows=len(result),paths=len(result)*len(PATHS)*len(c["seeds"])*c["draws"],
                         wall_s=perf_counter()-start))
    print("exact T15 soft native geometry, probability and coupled paths",len(result),flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","project","fit","forecast","score","verify"))
    parser.add_argument("--workers",type=int,default=18)
    args = parser.parse_args()
    if args.stage in ("project","score","verify"):
        {"project":project,"score":score,"verify":verify}[args.stage](args.workers)
    else:
        {"freeze":freeze,"fit":fit,"forecast":forecast}[args.stage]()
