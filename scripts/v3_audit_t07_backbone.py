"""Test native O–N context with frozen T07 windows and the same group-fold recipe."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import h5py
import joblib
import numpy as np

from prism.v2.operators import Structure, execute
from prism.v3.t07_backbone import ROLES, backbone_pairs
from scripts import v3_audit_t07_geometry as base

native, prior, write, digest = base.native, base.prior, base.write, base.digest
DEST = base.DEST.with_name("mdcath_v3_t07_backbone_v1")
CONFIG, PREFIX, PRED, SCORE, SUMMARY = (DEST/p for p in ("config.json", "prefixes.json.gz", "predictions.json.gz", "scores.json.gz", "summary.json"))
MODELS = Path("workdir")/DEST.name


def freeze():
    cfg, _, _ = base.registered()
    sources = [base.CONFIG, base.PREFIX, base.PRED, Path(__file__), Path("prism/v3/t07_backbone.py"), *map(Path,cfg["sources"])]
    cfg.update(commit=prior.git("rev-parse","HEAD"), sources={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in sources},
        candidates=ROLES, evidence="Same earlier group-held experiment, different mechanistic physical programs. Carbonyl O/amide N "
          "pairs are assigned by static geometry, including helix i+4 and cross-region partners. Compare atom-distance and patch "
          "contact, not chemically assigned hydrogen-bond labels. Freeze all choices before outer scoring. No new labels, groups "
          "or temperatures. Use unchanged C-alpha probe outputs for target and global baseline checks.")
    write(CONFIG, cfg)


def registered():
    cfg = native.read(CONFIG)
    if any(digest(Path(p)) != h for p,h in cfg["sources"].items()):
        raise ValueError("the registered backbone experiment sources changed")
    return cfg, *base.registered()[1:]


def reference(group, case):
    _, _, ca = base.ca_reference(group, case)
    ordered = {key:j for j,key in enumerate(ca)}
    records = base.mdcath_pdb_records(group)
    keys = base.md_residue_keys(records)
    names = [line[12:16].strip() for line in records]
    counts = Counter((key,name) for key,name in zip(keys,names,strict=True))
    indices = np.asarray([i for i,(key,name) in enumerate(zip(keys,names,strict=True))
                         if name in ("N","O") and key in ordered and counts[key,name]==1])
    coords = np.array([[float(records[i][k:k+8]) for k in (30,38,46)] for i in indices])/10.
    addresses = [keys[i] for i in indices]
    atoms = np.asarray([names[i] for i in indices])
    geometry = Structure(coords[None], np.ones(len(indices)), np.asarray([ordered[k] for k in addresses]),
        np.asarray([records[i][17:20] for i in indices]), atoms, np.asarray([k[0]+k[1] for k in addresses]), atoms)
    return geometry, indices, addresses


def extract_case(job):
    case, previous = job
    tick = perf_counter()
    path = base.root()/case["file"]
    if base.t07._tag(path) != case["file_stat"]:
        raise ValueError("changed native HDF5 source")
    with h5py.File(path,"r") as file:
        domain = base.md_group(file)
        ref, indices, keys = reference(domain, case)
        bindings = {q["query"]:backbone_pairs(ref,q["residues"],helix=q["code"]=="H")
                    for q in case["queries"] if not q["heldout_query"]}
        programs = {}
        for query, items in bindings.items():
            programs[query] = []
            for p in items:
                row = base.serialize_pair(ref,keys,p)
                for name, slots in (("primary",p.primary),("alternate",p.alternate)):
                    row[name] = [[(list(keys[i]),str(ref.atom_name[i])) for i in group] for group in slots]
                programs[query].append(row)
        sources = []
        for s in previous["sources"]:
            source = domain[str(s["temperature_k"])][str(s["replica"])]["coords"]
            times = [np.asarray(q["origins"], dtype=int)[:,None]-np.arange(2,-1,-1) for q in s["queries"]]
            frames = np.unique(np.concatenate(times))
            observed = replace(ref, xyz_nm=np.asarray(source[frames], dtype=np.float64)[:,indices]/10.) if len(frames) else None
            queries = []
            for original, origins in zip(s["queries"],times,strict=True):
                key = original["query"]
                measured = {}
                if len(origins):
                    at = np.searchsorted(frames,origins)
                    for p, info in zip(bindings[key],programs[key],strict=True):
                        primary, swap = (execute(node,observed)[at] for node in (p.node,p.replacement))
                        valid = np.asarray(original["valid_geometry"], dtype=bool) & np.isfinite(primary).all(1) & np.isfinite(swap).all(1)
                        measured[p.role] = dict(main=np.where(valid[:,None],base.offset(primary,info["reference"],p.node.op),0.).tolist(),
                            swap=np.where(valid[:,None],base.offset(swap,info["alt_reference"],p.node.op),0.).tolist(),valid=valid.tolist())
                queries.append(dict(query=key,origins=original["origins"],candidates=measured))
            sources.append(dict(temperature_k=s["temperature_k"],replica=s["replica"],projected_frames=len(frames),queries=queries))
    if base.t07._tag(path) != case["file_stat"]:
        raise ValueError("native HDF5 fingerprint changed during read-only extraction")
    return dict(cluster=case["cluster"],programs=programs,sources=sources,seconds=perf_counter()-tick)


def extract(workers):
    cfg, _, cases = registered()
    history = {d["cluster"]:d for d in native.read_gzip(base.PREFIX)["records"]}
    tick = perf_counter()
    records = prior.parallel(extract_case,((c,history[c["cluster"]]) for c in cases),workers)
    native.writez(PREFIX,dict(config_sha256=digest(CONFIG),records=records,wall_s=perf_counter()-tick,workers=workers))


def assemble(previous, measured, temp):
    data = base.assemble(previous,temp)
    n = len(data["ids"])
    spectra = (n,len(ROLES),3)
    data.update(phys=np.zeros(spectra),alt=np.zeros(spectra),mask=np.zeros(spectra[:2],dtype=bool),
                physical_static=np.zeros((n,len(ROLES),len(ROLES)+4)))
    lookup = {key:i for i,key in enumerate(data["ids"])}
    index = set()
    for d in measured:
        for src in d["sources"]:
            if src["temperature_k"]!=temp:
                continue
            for q in src["queries"]:
                windows = [(d["cluster"],temp,src["replica"],q["query"],o) for o in q["origins"]]
                rows = [lookup[k] for k in windows]
                index.update(windows)
                specs = {p["role"]:p for p in d["programs"][q["query"]]}
                for role,x in q["candidates"].items():
                    c = ROLES.index(role)
                    p = specs[role]
                    data["phys"][rows,c] = x["main"]
                    data["alt"][rows,c] = x["swap"]
                    data["mask"][rows,c] = x["valid"]
                    data["physical_static"][rows,c,c] = 1.
                    data["physical_static"][rows,c,-4:] = (np.log1p(p["address_count"]),np.log1p(p["physical_extent"]),
                                                             p["reference"],p["midpoint_spread"])
    if index != set(lookup):
        raise ValueError("backbone context changed the original query windows")
    return data


def predict_holdout(data, forecasts, mem, finite, rank):
    target, geom, whole = forecasts
    default = target[:,mem]
    candidates = geom["phys"][:,:len(base.ALLOCATIONS)]
    scores = np.full(candidates.shape,-np.inf)
    row, a, op = np.where(np.isfinite(candidates))
    scores[row,a,op] = rank.predict(base.rank_inputs(data,row,a,op))
    a,j = np.unravel_index(scores.reshape(len(scores),-1).argmax(1),scores.shape[1:])
    row = np.arange(len(scores))
    usable = np.isfinite(scores[row,a,j])
    fallback = lambda values: np.where(np.isfinite(values),values,default)
    p = dict(target3=target[:,2],target_tuned=default,global_rg=fallback(whole),learned=fallback(geom["phys"][row,a,j]),
        swap=fallback(geom["alt"][row,a,j]),static_only=fallback(geom["zero"][row,a,j]),
        additional_32_bytes=fallback(geom["phys"][row,-1,j]),finite=fallback(candidates[:,finite[0],finite[1]]))
    p.update((f"fixed/{role}",fallback(geom["phys"][:,0,i])) for i,role in enumerate(ROLES))
    action = [(base.ALLOCATIONS[a[i]],ROLES[j[i]]) if v else None for i,v in enumerate(usable)]
    return p,action


def run_fold(job):
    cfg,temp,data,labels,held,old = job
    tick = perf_counter()
    folds = cfg["sequence_folds"]
    calibrate = (held+1)%5
    fit = base.select_rows(data,folds,set(range(5))-{held,calibrate})
    calibration = base.select_rows(data,folds,{calibrate})
    initial = base.fit_predictors(cfg,fit,labels)
    y = np.asarray([labels[k] is not None for k in calibration["ids"]])
    mem,opt,rank,_,_ = base.choose_controls(calibration,y,base.probabilities(initial,calibration,interventions=False),cfg)
    training = base.select_rows(data,folds,set(range(5))-{held})
    test = base.select_rows(data,folds,{held})
    if any(folds[k[0]]==held for k in labels) or [list(k) for k in test["ids"]] != old["test_ids"]:
        raise ValueError("held labels leaked to a new representation or scope changed")
    trained = base.fit_predictors(cfg,training,labels)
    probs,action = predict_holdout(test,base.probabilities(trained,test,interventions=True),mem,opt,rank)
    for key in ("target3","target_tuned","global_rg"):
        np.testing.assert_array_equal(probs[key],old["prediction"][key])
    model = MODELS/f"backbone_{temp}_fold{held}.joblib"
    joblib.dump(dict(trained=trained,memory=mem,finite=opt,rank=rank),model,compress=3)
    return dict(temperature_k=temp,held=held,fit_groups=sorted({k[0] for k in training["ids"]}), test_ids=test["ids"],
        actions=action,prediction={a:p.tolist() for a,p in probs.items()},model=str(model),model_sha256=digest(model),
        tuned_history=mem+1,finite=(base.ALLOCATIONS[opt[0]],ROLES[opt[1]]),seconds=perf_counter()-tick)


def predict(workers):
    cfg, _, _ = registered()
    committed(PREFIX)
    left = native.read_gzip(base.PREFIX)["records"]
    b = native.read_gzip(PREFIX)
    if b["config_sha256"] != digest(CONFIG):
        raise ValueError("backbone prefix lineage changed")
    labels = base.locked_label_index()
    old = {(x["temperature_k"],x["held"]):x for x in native.read_gzip(base.PRED)["records"]}
    MODELS.mkdir(parents=True,exist_ok=True)
    tick = perf_counter()
    corpus = {t:assemble(left,b["records"],t) for t in cfg["temperatures"]}
    jobs = [(cfg,t,x,{k:labels[k] for k in x["ids"] if cfg["sequence_folds"][k[0]]!=held},held,old[t,held])
            for t,x in corpus.items() for held in range(5)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(run_fold,jobs))
    native.writez(PRED,dict(config_sha256=digest(CONFIG),prefix_sha256=digest(PREFIX),records=records,
                           wall_s=perf_counter()-tick,worker_s=sum(x["seconds"] for x in records),workers=workers))


def committed(path):
    if prior.git("rev-parse",f"HEAD:{path}")!=prior.git("hash-object",str(path)):
        raise ValueError(f"physical checkpoint is not sealed: {path}")


def score():
    cfg, _, _ = registered()
    for path in (CONFIG,PREFIX,PRED):
        committed(path)
    forecasts = native.read_gzip(PRED)
    if (forecasts["config_sha256"],forecasts["prefix_sha256"])!=(digest(CONFIG),digest(PREFIX)):
        raise ValueError("sealed forecast geometry differs")
    labels = base.locked_label_index()
    rows = []
    for block in forecasts["records"]:
        for i,(key,action) in enumerate(zip(block["test_ids"],block["actions"],strict=True)):
            key = tuple(key)
            if key[0] in block["fit_groups"] or cfg["sequence_folds"][key[0]] != block["held"]:
                raise ValueError("score is not held by sequence group")
            onset = labels.pop(key)
            rows.append(dict(key=key,fold=block["held"],onset=onset,action=action,
                loss={name:(v[i]-(onset is not None))**2 for name,v in block["prediction"].items()}))
    if labels:
        raise ValueError("backbone forecasts missed original native labels")
    native.writez(SCORE,dict(predictions_sha256=digest(PRED),rows=rows))
    write(SUMMARY,dict(predictions_sha256=digest(PRED),scores_sha256=digest(SCORE),tracks=base.analyze(cfg,rows)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","extract","predict","score"))
    parser.add_argument("--workers",type=int,default=14)
    args = parser.parse_args()
    if args.stage in ("freeze","score"):
        {"freeze":freeze,"score":score}[args.stage]()
    else:
        {"extract":extract,"predict":predict}[args.stage](args.workers)
