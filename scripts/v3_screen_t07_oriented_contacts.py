"""Assess native explicit-H directional context at unchanged T07 risk windows."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import h5py
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from prism.v3 import t07_oriented_contacts as contact
from scripts import v3_audit_t07_spatial_memory as prior
from scripts import v3_rollout_t07_additive_memory as archive


base = prior.origin
READ, READZ, WRITE, DIGEST, SEAL, COMMITTED = prior.read, prior.readz, prior.write, prior.digest, prior.seal_gzip, archive.committed
DEST = prior.DEST.with_name("mdcath_v3_t07_oriented_contacts_v1")
CONFIG, PREFIX, PRED, RAW, SUMMARY, AUDIT = (DEST / n for n in (
    "config.json", "prefixes.json.gz", "predictions.json.gz", "scores.json.gz", "summary.json", "audit.json"))
TARGET = ("plain", "target", "target_derived")
AUX = ("distance", "orientation", "swap")
MATCHED = (*AUX, "target_matched")
ARMS = (*TARGET, *MATCHED, "swap_intervention", "target_tuned")


def freeze():
    original, _, _ = prior.registered()
    files = (Path(__file__), Path(contact.__file__), prior.CONFIG, prior.PREFIX, prior.PRED, prior.SCORE,
             base.CONFIG, Path(base.controls.COVERAGE_CONFIG))
    keys = ("sequence_folds", "temperatures", "seed", "bootstrap_draws", "primary_interval", "brier_minimum",
            "hgb", "metric", "label", "horizon_ns", "resolution_ns")
    WRITE(CONFIG, dict(**{k: original[k] for k in keys}, commit=base.prior.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): DIGEST(p) for p in files},
        arms=ARMS, maximum_bytes=24,
        budget="Three exact target uint16 counts (6 bytes), reconstructed at original float32 precision. "
               "Each geometric arm additionally keeps current value and latest difference in float64 (22 bytes total). "
               "Target-derived features use the same three counts. Static geometry is common to matched arms.",
        projection="On embedded PDB pick up to three short O–N pairs associated with the named target. "
                   "Prefer native i-to-i+4 inside helices or cross-region partners for strands. Restrict to "
                   "explicit H/HN donors and C/O acceptors. Substitute partners by the closest static O–N "
                   "distance with the query endpoint retained. Use frozen legal prefixes only.",
        comparison="Use distance and directional score on the same mapped pairs. The directional score multiplies "
                   "soft O–N proximity by the positive unit-vector cosines for C–O, O-to-H and N–H, H-to-O. "
                   "Fit a separate replacement arm and apply a fixed-model replacement. Use the same valid "
                   "windows for the three dynamic arms and a refitted target-only control. Return the strong "
                   "pure target if the required geometry is unavailable.",
        evaluation="Temperature-specific native endpoint Brier on all original 21,596 risk windows. "
                   "Both replicas per sequence and source are held together. Choose pure target strategy on "
                   "a nested calibration fold. Keep original 0.01 Brier gate and evaluate both replicas "
                   "separately. The probe runs only on canonical training sources and does not generate paths."))


def registered():
    cfg = READ(CONFIG)
    if any(DIGEST(Path(p)) != h for p,h in cfg["sources"].items()):
        raise ValueError("frozen T07 oriented-contact dependency changed")
    return cfg, *prior.registered()[1:]


def atom_addresses(domain, case):
    _, _, reference_residues = base.ca_reference(domain, case)
    rows = base.mdcath_pdb_records(domain)
    addresses = base.md_residue_keys(rows)
    names = [r[12:16].strip() for r in rows]
    counts = Counter(zip(addresses, names, strict=True))
    atoms = {a: {} for a in reference_residues}
    for i, (res, name) in enumerate(zip(addresses, names, strict=True)):
        if res not in atoms or counts[res, name] != 1 or name not in ("C", "O", "N", "HN", "H"):
            continue
        label = "H" if name in ("H", "HN") else name
        atoms[res].setdefault(label, i)
    pos = np.asarray([[float(row[i:i+8]) for i in (30,38,46)] for row in rows])/10.
    return pos, [atoms[a] for a in reference_residues], [a[0]+a[1] for a in reference_residues], addresses, names


def extract_case(job):
    case, previous = job
    tick = perf_counter()
    path = base.root()/case["file"]
    if base.t07._tag(path) != case["file_stat"]:
        raise ValueError("T07 native source changed before projection")
    programs, rows = {}, []
    with h5py.File(path, "r") as file:
        domain = base.md_group(file)
        reference, atom_map, chains, addresses, names = atom_addresses(domain, case)
        supports = {}
        for q in (x for x in case["queries"] if not x["heldout_query"]):
            name = q["query"]
            p, swap = contact.bind(reference, atom_map, chains, q["residues"], helix=q["code"]=="H")
            supports[name] = (p, swap)
            static = [0.]*5
            if p:
                d, v = contact.measure(reference[None], p)
                d_swap, v_swap = contact.measure(reference[None], swap)
                static = [float(len(p)), *map(float,(d[0],v[0],d_swap[0],v_swap[0]))]
            programs[name] = dict(physical={a: [[[list(addresses[i]), names[i]] for i in pair] for pair in b]
                                           for a,b in (("main",p),("swap",swap))}, static=static)
        frames_read = 0
        for temp in sorted({q["temp"] for q in previous["traces"]}):
            for replica in case["replicas"]:
                traces = [r for r in previous["traces"] if (r["temp"],r["replica"]) == (temp,replica)]
                grids = [np.asarray(r["origins"], dtype=int)[:,None] - np.arange(2,-1,-1) for r in traces]
                frames = np.unique(np.concatenate(grids)) if grids else np.empty(0,dtype=int)
                source = domain[str(temp)][str(replica)]["coords"]
                if len(frames) and (frames[0] < 0 or frames[-1] >= len(source) or source.shape[1] != len(reference)):
                    raise ValueError("directional T07 projection changed the legal prefix or atom table")
                coordinates = np.asarray(source[frames],dtype=float)/10. if len(frames) else None
                frames_read += len(frames)
                for q, grid in zip(traces, grids, strict=True):
                    key = q["query"]
                    if not len(grid):
                        continue
                    p, swap = supports[key]
                    count = contact.pack_target(q["target"],len(previous["programs"][key]["residues"]))
                    signal = np.zeros((len(grid),3,2),dtype=float)
                    valid = np.zeros(len(grid),dtype=bool)
                    if p:
                        lookup = np.searchsorted(frames,grid)
                        d,v = contact.measure(coordinates,p)
                        _,other = contact.measure(coordinates,swap)
                        signal = np.stack((d[lookup],v[lookup],other[lookup]),axis=1)
                        valid = (contact.bond_validity(coordinates, [*p,*swap])[lookup]).all(axis=1) & np.isfinite(signal).all(axis=(1,2))
                        signal = np.stack((signal[:,:,-1],signal[:,:,-1]-signal[:,:,-2]),axis=-1)
                        signal[~valid] = 0.
                    rows.append(dict(temp=temp,replica=replica,query=key,origins=q["origins"],counts=count.tolist(),
                        size=len(previous["programs"][key]["residues"]), helix=previous["programs"][key]["code"]=="H",
                        valid=valid.tolist(), features=signal.tolist()))
    if base.t07._tag(path) != case["file_stat"]:
        raise ValueError("T07 native source changed during projection")
    return dict(cluster=case["cluster"], programs=programs,traces=rows,frames=frames_read,worker_s=perf_counter()-tick)


def extract(workers):
    _, _, cases = registered()
    COMMITTED(CONFIG)
    originals = {r["cluster"]:r for r in READZ(prior.PREFIX)["records"]}
    tick = perf_counter()
    rows = base.prior.parallel(extract_case, ((c, originals[c["cluster"]]) for c in cases), workers)
    SEAL(PREFIX, dict(config=DIGEST(CONFIG), records=rows, wall_s=perf_counter()-tick,
                      worker_s=sum(r["worker_s"] for r in rows)))


def table(rows,temp):
    means, statics, valid, ids, history = [],[],[],[],[]
    for r in rows:
        for z in r["traces"]:
            if z["temp"] != temp:
                continue
            n = len(z["origins"])
            counts = np.asarray(z["counts"],dtype=np.uint16)
            ids.extend((r["cluster"],temp,z["replica"],z["query"],o) for o in z["origins"])
            history.extend((counts/z["size"]).astype(np.float32))
            statics.extend([[float(np.log(z["size"])),float(z["helix"]),*r["programs"][z["query"]]["static"]]]*n)
            valid.extend(z["valid"])
            means.extend(z["features"])
    x, static, hist = np.asarray(means), np.asarray(statics), np.asarray(history,dtype=float)
    target = np.column_stack((static,hist))
    rates = np.column_stack((hist[:,-1]-hist[:,-2],hist.mean(axis=1)))
    arms = dict(plain=np.column_stack((static[:,:2],hist)),target=target,target_derived=np.column_stack((target,rates)))
    arms |= {a:np.column_stack((target,x[:,i])) for i,a in enumerate(AUX)}
    arms["target_matched"] = target
    if len(ids)!=len(set(ids)):
        raise ValueError("directional T07 duplicated original risk windows")
    return ids,np.asarray(valid,dtype=bool),arms


def predict_fold(job):
    cfg,temp,fold,data,labels = job
    tick = perf_counter()
    ids,valid,x = data
    g = np.asarray([cfg["sequence_folds"][k[0]] for k in ids])
    fit, held, tune = np.flatnonzero(g!=fold),np.flatnonzero(g==fold),np.flatnonzero(g==(fold+1)%5)
    learning = fit[g[fit]!=(fold+1)%5]
    target = lambda ix: [labels[ids[i]] is not None for i in ix]
    search = {}
    for arm in TARGET:
        model = HistGradientBoostingClassifier(**cfg["hgb"]).fit(x[arm][learning],target(learning))
        prob = model.predict_proba(x[arm][tune])[:,1]
        search[arm] = float(base.prior.equal_clusters((ids[i][0],s) for i,s in zip(
            tune,(prob-target(tune))**2,strict=True)).mean())
    best = min(search,key=search.get)
    models, predictions = {},{}
    for arm in (*TARGET,*MATCHED):
        scope = fit[valid[fit]] if arm in MATCHED else fit
        models[arm] = HistGradientBoostingClassifier(**cfg["hgb"]).fit(x[arm][scope],target(scope))
        predictions[arm] = models[arm].predict_proba(x[arm][held])[:,1]
    predictions["target_tuned"] = predictions[best]
    predictions["swap_intervention"] = models["orientation"].predict_proba(x["swap"][held])[:,1]
    for arm in (*MATCHED,"swap_intervention"):
        predictions[arm] = np.where(valid[held],predictions[arm],predictions["target_tuned"])
    file = DEST/f"model_t{temp}_{fold}.joblib"
    with file.open("xb") as stream:
        joblib.dump(models,stream,compress=3)
    return dict(temp=temp,fold=fold,ids=[ids[i] for i in held],available=valid[held].tolist(),target_choice=best,
                probabilities={a: b.tolist() for a,b in predictions.items()}, calibration=search,
                fit_groups=sorted({ids[i][0] for i in fit}),model=str(file),model_sha=DIGEST(file),worker_s=perf_counter()-tick)


def predict(workers):
    cfg, _, _ = registered()
    COMMITTED(PREFIX)
    prefix = READZ(PREFIX)
    if prefix["config"] != DIGEST(CONFIG):
        raise ValueError("T07 directional prefix seal changed")
    known = base.locked_label_index()
    dat = {t:table(prefix["records"],t) for t in cfg["temperatures"]}
    jobs = ((cfg,t,fold,dat[t],
             {k:known[k] for k in dat[t][0] if cfg["sequence_folds"][k[0]]!=fold})
            for t in cfg["temperatures"] for fold in range(5))
    tick = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(predict_fold,jobs))
    SEAL(PRED,dict(config=DIGEST(CONFIG),prefix=DIGEST(PREFIX),folds=rows,wall_s=perf_counter()-tick,
                  worker_s=sum(r["worker_s"] for r in rows)))


def sealed():
    p = READZ(PRED)
    COMMITTED(PRED,*(Path(r["model"]) for r in p["folds"]))
    if (p["config"],p["prefix"]) != (DIGEST(CONFIG),DIGEST(PREFIX)) or any(
            DIGEST(Path(r["model"]))!=r["model_sha"] for r in p["folds"]):
        raise ValueError("T07 directional forecasts changed since sealing")
    return p


def scored(p):
    reference = base.locked_label_index()
    previous = {tuple(r["key"]):r for r in READZ(prior.SCORE)}
    rows, max_diff = [],0.
    for fold in p["folds"]:
        for i,key in enumerate(map(tuple,fold["ids"])):
            event = reference.pop(key) is not None
            old = previous.pop(key)
            probs = {a:fold["probabilities"][a][i] for a in ARMS}
            brier = {a:(v-event)**2 for a,v in probs.items()}
            max_diff = max(max_diff,abs(old["loss"]["target_h3"]-brier["plain"]))
            if key[0] in fold["fit_groups"]:
                raise ValueError("held T07 scoring group was included in fitted probes")
            rows.append(dict(key=key,event=event,available=fold["available"][i],risk=brier,
                             pred=probs,fold=fold["fold"],target_choice=fold["target_choice"]))
    if max_diff>1e-12 or reference or previous or len(rows)!=21596:
        raise ValueError(f"exact T07 endpoint, coverage or H3 baseline changed: {max_diff}")
    return rows,max_diff


def summarize(cfg,rows):
    out = {}
    for t in cfg["temperatures"]:
        result = {}
        for name, rep in (("all",None),("R0",0),("R1",1),("available",None)):
            active = [r for r in rows if r["key"][1]==t and (rep is None or r["key"][2]==rep)
                      and (name!="available" or r["available"])]
            by = base.prior.equal_clusters((r["key"][0],[r["risk"][a] for a in ARMS]) for r in active)
            boot = by[np.random.default_rng(cfg["seed"]).integers(len(by),size=(cfg["bootstrap_draws"],len(by)))].mean(axis=1)
            means = dict(zip(ARMS,by.mean(axis=0),strict=True))
            contrasts = {}
            for arm in (*AUX,"swap_intervention"):
                contrasts[arm] = {}
                for ref in ("plain","target_tuned","target_matched","distance","swap"):
                    if ref!=arm:
                        delta = boot[:,ARMS.index(arm)]-boot[:,ARMS.index(ref)]
                        alpha = (1-cfg["primary_interval"])/2
                        contrasts[arm][ref] = dict(delta=means[arm]-means[ref],interval=np.quantile(delta,[alpha,1-alpha]).tolist())
            result[name] = dict(windows=len(active),available=sum(r["available"] for r in active),clusters=len(by),
                                means=means,contrasts=contrasts)
        out[str(t)] = result
    return out


def score():
    cfg, _, _ = registered()
    tick = perf_counter()
    rows, delta = scored(sealed())
    SEAL(RAW,rows)
    WRITE(SUMMARY,dict(forecast=DIGEST(PRED),score=DIGEST(RAW),plain_max_error=delta,tracks=summarize(cfg,rows),
                       wall_s=perf_counter()-tick))


def verify():
    cfg, _, _ = registered()
    COMMITTED(SUMMARY,RAW)
    p = sealed()
    records = READZ(PREFIX)["records"]
    blocks = {t:table(records,t) for t in cfg["temperatures"]}
    n = 0
    for fold in p["folds"]:
        ids,valid,x = blocks[fold["temp"]]
        idx = np.asarray([i for i,k in enumerate(ids) if cfg["sequence_folds"][k[0]]==fold["fold"]])
        if [list(ids[i]) for i in idx]!=fold["ids"]:
            raise ValueError("oriented-contact replay changed native risk order")
        model = joblib.load(fold["model"])
        reconstructed = {a:model[a].predict_proba(x[a][idx])[:,1] for a in (*TARGET,*MATCHED)}
        reconstructed["target_tuned"] = reconstructed[fold["target_choice"]]
        reconstructed["swap_intervention"] = model["orientation"].predict_proba(x["swap"][idx])[:,1]
        for a in (*MATCHED,"swap_intervention"):
            reconstructed[a] = np.where(valid[idx],reconstructed[a],reconstructed["target_tuned"])
        if any(not np.array_equal(v,fold["probabilities"][a]) for a,v in reconstructed.items()):
            raise ValueError("oriented-contact forecasts did not replay")
        n += len(idx)*len(reconstructed)
    rows,delta = scored(p)
    recorded = READ(SUMMARY)
    if rows != READZ(RAW) or summarize(cfg,rows) != recorded["tracks"] or delta!=recorded["plain_max_error"]:
        raise ValueError("T07 directional native scores did not replay")
    WRITE(AUDIT,dict(exact=True,probabilities=n,windows=len(rows),baseline_max_error=delta))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","extract","predict","score","verify"))
    cli.add_argument("--workers",type=int,default=12)
    args = cli.parse_args()
    if args.stage in ("extract","predict"):
        {"extract":extract,"predict":predict}[args.stage](args.workers)
    else:
        {"freeze":freeze,"score":score,"verify":verify}[args.stage]()
