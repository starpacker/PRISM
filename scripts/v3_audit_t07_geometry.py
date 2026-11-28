"""Group-held T07 audit of atom-addressed geometry versus target memory."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import tomllib

import h5py
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge

from prism.data import md_group, md_residue_keys, mdcath_pdb_records
from prism.v2.operators import Structure, execute, gyration
from prism.v3.t07_physical import candidate_pairs, layout_features
from scripts import v2_benchmark_mdcath_t07 as t07
from scripts import v2_benchmark_mdcath_t07_controls as controls
from scripts import v3_audit_auxiliary_opportunity as prior

DEST = prior.DEST.with_name("mdcath_v3_t07_geometry_v1")
CONFIG, PREFIX, PRED, SCORE, SUMMARY = (DEST / p for p in (
    "config.json", "prefixes.json.gz", "predictions.json.gz", "scores.json.gz", "summary.json"))
MODELS = Path("workdir") / DEST.name
native, write, digest = prior.native, prior.native.coverage._write, prior.native.file_hash
ROLES = ("region_span", "region_bend", *(f"packing_{op}_{i}" for op in ("span", "contact") for i in (1, 2, 3)),
         "outside_span", "outside_contact")
ALLOCATIONS = ((2, 1), (1, 2))
SEED = 20270226


def root():
    return Path(tomllib.loads(Path("configs/local.toml").read_text())["paths"]["mdcath"])


def roster(protocol):
    train = [case for case in protocol["domains"] if case["track"] == "train"]
    if (len(train) != 96 or len({c["cluster"] for c in train}) != len(train)
            or len({c["system"][:4] for c in train}) != len(train)
            or {c["cluster"] for c in train} != set(protocol["groups"]["train"])
            or any(c["replicas"] != [0, 1] for c in train)):
        raise ValueError("unexpected native T07 training membership")
    return train


def freeze():
    if CONFIG.exists():
        raise FileExistsError(CONFIG)
    protocol, _, source = controls.load_inputs()
    train = roster(protocol)
    order = sorted((c["cluster"] for c in train), key=lambda x: sha256(f"{SEED}:{x}".encode()).digest())
    dependencies = [Path(__file__), Path("prism/v3/t07_physical.py"), Path("prism/v2/operators.py"),
                    Path("prism/data.py"), Path(t07.__file__), Path(controls.__file__), t07.CANONICAL,
                    Path(controls.COVERAGE_CONFIG)]
    write(CONFIG, dict(
        commit=prior.git("rev-parse", "HEAD"), sources={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in dependencies},
        outcomes_source=source, sequence_folds={cluster: i % 5 for i, cluster in enumerate(order)},
        cases=[{k: c[k] for k in ("system", "cluster", "replicas", "file", "file_stat")} for c in train],
        temperatures=protocol["temperatures"], metric=protocol["metric"], resolution_ns=protocol["stride_ns"],
        history_ns=protocol["history_ns"], horizon_ns=protocol["horizon_ns"], label=protocol["label"],
        coverage_gate=protocol["coverage_gate"], candidates=ROLES, slots=ALLOCATIONS,
        seed=SEED, bootstrap_draws=5000, primary_interval=1-.05/3, brier_minimum=.01,
        hgb=controls.HGB, ridge=.5, geometry_bond_limit_nm=.60,
        data="Only the registered 96 train clusters and their two replicas at each temperature. Query, "
             "eligibility and onset rule stay unchanged. Native C-alpha coordinates and DSSP may be read only "
             "on permitted three-frame prefixes in projection. Development and confirmation files stay outside this run.",
        capacity="Core comparison uses target H3 versus H2+one or H1+two observations of one physically named "
                 "auxiliary. Dynamic state is three float64 scalars. H3+one is a separately reported 32-byte diagnostic. "
                 "Use target-only H1/H2/H3 to select an at-most-24-byte control. Same-budget H2+global C-alpha Rg checks generic unfolding.",
        binding="Static embedded PDB produces fixed same-operator auxiliary/comparator pairs. Replace only the "
                "auxiliary physical support, keep nominated program metadata, capacity and estimator identical. "
                "Static-only replay holds its value at reference (zero deformation). Invalid geometric windows fall back to tuned target.",
        cv="For each of five outer folds and three temperatures, the next fold is calibration. First fit "
           "predictors on the other three folds to choose history, a finite layout and a static region ranker. "
           "Refit probability probes on the four outer training folds, seal inference from held prefixes before scoring. "
           "Both replicas and all temperatures of every sequence/accession group share one fold.",
        statistics="Native terminal event Brier, equal windows within cluster and clusters within temperature. "
                   "Bootstrap paired cluster risk. Report at most one nominal primary ranker vs tuned history per temperature, "
                   "same-operator and global controls, exact fallback counts, and separately the independent training replicas.",
    ))


def registered():
    cfg = native.read(CONFIG)
    if any(digest(Path(p)) != h for p, h in cfg["sources"].items()):
        raise ValueError("registered T07 source changed")
    protocol = native.read(controls.COVERAGE_CONFIG)
    return cfg, protocol, roster(protocol)


def ca_reference(group, expected):
    if sha256(group["pdbProteinAtoms"][()]).hexdigest() != expected["reference_pdb_sha256"]:
        raise ValueError("changed static mdCATH structure")
    records = mdcath_pdb_records(group)
    ca = np.array([i for i, line in enumerate(records) if line[12:16].strip() == "CA"])
    keys = md_residue_keys(records)
    names = [records[i][17:20].strip() for i in ca]
    xyz = np.asarray([[float(records[i][k:k+8]) for k in (30, 38, 46)] for i in ca]) / 10.
    addresses = [keys[i] for i in ca]
    if len(ca) != expected["n_residues"] or len(set(addresses)) != len(ca):
        raise ValueError("C-alpha inventory does not match exact DSSP residue table")
    chains = [k[0] + k[1] for k in addresses]
    structure = Structure(xyz[None], np.full(len(ca), 12.), np.arange(len(ca)), np.array(names),
                          np.full(len(ca), "CA"), np.array(chains), np.full(len(ca), "C"))
    return structure, ca, addresses


def serialize_pair(ref, addresses, pair):
    members = [i for group in pair.primary for i in group]
    alternative = [i for group in pair.alternate for i in group]
    support = ref.xyz_nm[0, members]
    value, replacement = (float(execute(node, ref)[0]) for node in (pair.node, pair.replacement))
    return dict(role=pair.role, op=pair.node.op, reference=value, alt_reference=replacement,
        definition=repr(pair.node), alt_definition=repr(pair.replacement),
        primary=[[(list(addresses[i]), "CA") for i in grp] for grp in pair.primary],
        alternate=[[(list(addresses[i]), "CA") for i in grp] for grp in pair.alternate],
        address_count=len(set(members)), alternate_address_count=len(set(alternative)),
        midpoint_spread=float(np.sqrt(np.mean(np.sum((support-support.mean(axis=0))**2, axis=1)))),
        physical_extent=int(max(members)-min(members)))


def offset(values, reference, op):
    scale = max(reference, .30) if op in ("distance", "gyration") else np.pi if op == "angle" else 1.
    return (values-reference)/scale


def extract_case(job):
    case, cfg, protocol = job
    started = perf_counter()
    path = root() / case["file"]
    if t07._tag(path) != case["file_stat"]:
        raise ValueError("native T07 file fingerprint changed")
    width, horizon = t07.window_grid(protocol)
    with h5py.File(path, "r") as file:
        domain = md_group(file)
        ref, ca, addresses = ca_reference(domain, case)
        atoms = int(domain.attrs["numProteinAtoms"])
        regions = [q for q in case["queries"] if not q["heldout_query"]]
        if any([list(addresses[i]) for i in q["residues"]] != q["pdb_residue_keys"] for q in regions):
            raise ValueError("registered T07 query residue keys do not bind")
        local = [candidate_pairs(ref, q["residues"]) for q in regions]
        specs = {q["query"]: [serialize_pair(ref, addresses, p) for p in pairs] for q, pairs in zip(regions, local, strict=True)}
        overlap = (np.linalg.norm(np.diff(ref.xyz_nm[0], axis=0), axis=-1) < .46) & (ref.chain_id[1:] == ref.chain_id[:-1])
        rg_static = float(execute(gyration(mass_weighted=False), ref)[0])
        sources, slices = [], 0
        for temp in cfg["temperatures"]:
            for replica in case["replicas"]:
                series = domain[str(temp)][str(replica)]
                dataset = series["coords"]
                labels = series["dssp"]
                if (dataset.attrs.get("unit") != "Angstrom" or dataset.shape != (int(series.attrs["numFrames"]), atoms, 3)
                        or labels.shape != (dataset.shape[0], len(ca))):
                    raise ValueError("mdCATH coordinate and label order differ")
                n = min(protocol["max_frames"], len(dataset))
                starts = np.array(t07.origin_grid(protocol, "train", n), dtype=int)
                window = starts[:, None] - np.arange(width-1, -1, -1)
                frames = np.unique(window)
                native_dssp = labels[frames]
                if not np.isin(native_dssp, t07.DSSP_SYMBOLS).all():
                    raise ValueError("illegal native DSSP within an observed prefix")
                native_dssp = native_dssp.astype("S1", copy=False)
                xyz = np.asarray(dataset[frames], dtype=np.float64)[:, ca] / 10.
                slices += len(frames)
                if not np.isfinite(xyz).all():
                    raise ValueError("nonfinite native coordinates")
                # Reject a wrapped chain in any of the three observed frames without using future coordinates.
                adjacent = np.linalg.norm(np.diff(xyz, axis=1), axis=-1)[:, overlap]
                legal = (adjacent <= cfg["geometry_bond_limit_nm"]).all(axis=-1)
                measured = replace(ref, xyz_nm=xyz)
                at = np.searchsorted(frames, window)
                glob = offset(execute(gyration(mass_weighted=False), measured), rg_static, "gyration")
                queries, k = [], dict(cluster=case["cluster"], system=case["system"], temperature_k=temp, replica=replica, track="train")
                for q, pairs in zip(regions, local, strict=True):
                    prefix = t07.regional_loss(native_dssp, q)[at]
                    keep = prefix[:, -1] < t07.THRESHOLD
                    valid = legal[at].all(axis=-1)[keep]
                    choices = {}
                    for item, info in zip(pairs, specs[q["query"]], strict=True):
                        p, w = (execute(n, measured)[at][keep] for n in (item.node, item.replacement))
                        ok = valid & np.isfinite(p).all(axis=-1) & np.isfinite(w).all(axis=-1)
                        choices[item.role] = dict(main=np.where(ok[:, None], offset(p, info["reference"], item.node.op), 0.).tolist(),
                            swap=np.where(ok[:, None], offset(w, info["alt_reference"], item.node.op), 0.).tolist(), valid=ok.tolist())
                    queries.append(dict(query=q["query"], size=len(q["residues"]), code=q["code"], origins=starts[keep].tolist(),
                        history=prefix[keep].tolist(), global_rg=glob[at][keep].tolist(), valid_geometry=valid.tolist(), candidates=choices))
                sources.append(dict(k, queries=queries))
    if t07._tag(path) != case["file_stat"]:
        raise ValueError("mdCATH file changed during read-only projection")
    return dict(cluster=case["cluster"], programs=specs, sources=sources, projected_frames=slices, seconds=perf_counter()-started)


def extract(workers):
    if PREFIX.exists():
        raise FileExistsError(PREFIX)
    cfg, protocol, train = registered()
    started = perf_counter()
    records = prior.parallel(extract_case, ((case, cfg, protocol) for case in train), workers)
    native.writez(PREFIX, dict(config_sha256=digest(CONFIG), records=records, wall_s=perf_counter()-started,
                              worker_s=sum(c["seconds"] for c in records), workers=workers))


def locked_label_index():
    _, raw, _ = controls.load_inputs()
    result = {}
    for r in raw["rows"]:
        if r["track"] != "train":
            continue
        base_key = r["cluster"], r["temperature_k"], r["replica"]
        for q in r["queries"]:
            onset = dict(q["positive_onset_frames"])
            for origin in q["eligible_origins"]:
                key = (*base_key, q["query"], origin)
                if key in result:
                    raise ValueError("duplicate authoritative T07 risk window")
                result[key] = onset.get(origin)
    return result


def assemble(records, temp):
    rows, shape, features, v, swaps, masks, history, global_rg, valid_geom = [], [], [], [], [], [], [], [], []
    for record in records:
        for d in record["sources"]:
            if d["temperature_k"] != temp:
                continue
            for q in d["queries"]:
                n = len(q["origins"])
                if not n:
                    continue
                rows.extend((d["cluster"], temp, d["replica"], q["query"], o) for o in q["origins"])
                history.extend(q["history"])
                global_rg.extend(q["global_rg"])
                valid_geom.extend(q["valid_geometry"])
                shape.extend([(np.log(q["size"]), float(q["code"] == "H"))]*n)
                specs = {p["role"]:p for p in record["programs"][q["query"]]}
                primary = np.zeros((n, len(ROLES), 3))
                counterpart = np.zeros_like(primary)
                exists = np.zeros(primary.shape[:2], dtype=bool)
                static = np.zeros((len(ROLES), len(ROLES)+4))
                for i, role in enumerate(ROLES):
                    if role not in specs:
                        continue
                    p, qv = specs[role], q["candidates"][role]
                    primary[:,i], counterpart[:,i], exists[:,i] = qv["main"], qv["swap"], qv["valid"]
                    static[i, i] = 1.
                    static[i, -4:] = (np.log1p(p["address_count"]), np.log1p(p["physical_extent"]),
                                       p["reference"], p["midpoint_spread"])
                features.append(np.broadcast_to(static, (n, *static.shape)))
                v.append(primary)
                swaps.append(counterpart)
                masks.append(exists)
    if len(rows) != len(set(rows)):
        raise ValueError("overlapping temperature fold windows")
    return dict(ids=rows, shape=np.asarray(shape), phys=np.concatenate(v), alt=np.concatenate(swaps),
                physical_static=np.concatenate(features), mask=np.concatenate(masks), target=np.asarray(history),
                global_rg=np.asarray(global_rg), valid_geom=np.asarray(valid_geom, dtype=bool))


def select_rows(data, fold_map, splits):
    valid = np.array([fold_map[x[0]] in splits for x in data["ids"]])
    return {k: ([v for v, keep in zip(payload, valid, strict=True) if keep] if k=="ids" else payload[valid])
            for k, payload in data.items()}


def matrix(data, slots, source="phys"):
    row, role = np.where(data["mask"])
    static = np.concatenate((data["shape"][row], data["physical_static"][row, role]), axis=1)
    val = np.zeros_like(data["phys"][row, role]) if source == "zero" else data[source][row, role]
    x = layout_features(data["target"][row], val, static, slots)
    return x, row, role


def fit_predictors(cfg, data, outcomes):
    y = np.array([outcomes[key] is not None for key in data["ids"]], dtype=int)
    if len(np.unique(y)) != 2:
        raise ValueError("registered training group lacks an event class")
    hgb = lambda: HistGradientBoostingClassifier(**cfg["hgb"])
    hist = {h: hgb().fit(layout_features(data["target"], None, data["shape"], (h, 0)), y) for h in (1, 2, 3)}
    geom = {}
    for slots in (*ALLOCATIONS, (3, 1)):
        x, rows, _ = matrix(data, slots)
        weights = 1 / data["mask"].sum(axis=1)[rows]
        geom[slots] = hgb().fit(x, y[rows], sample_weight=weights*len(x)/weights.sum())
    eligible = data["valid_geom"]
    whole = hgb().fit(layout_features(data["target"][eligible], data["global_rg"][eligible], data["shape"][eligible], (2, 1)),
                      y[eligible])
    return hist, geom, whole


def probabilities(models, data, *, interventions):
    hist, geom, whole = models
    t = np.stack([m.predict_proba(layout_features(data["target"], None, data["shape"], (h, 0)))[:, 1]
                  for h, m in hist.items()], axis=1)
    signals = {}
    for source in (("phys", "alt", "zero") if interventions else ("phys",)):
        preds = []
        for slots, m in geom.items():
            x, row, op = matrix(data, slots, source)
            prediction = np.full(data["mask"].shape, np.nan)
            prediction[row,op] = m.predict_proba(x)[:,1]
            preds.append(prediction)
        signals[source] = np.stack(preds, axis=1)
    w = whole.predict_proba(layout_features(data["target"], data["global_rg"], data["shape"], (2, 1)))[:,1]
    return t, signals, np.where(data["valid_geom"], w, np.nan)


def rank_inputs(data, row, allocation, op):
    # Only static mapping descriptors participate in the per-query layout decision.
    return np.column_stack((data["shape"][row], data["physical_static"][row, op], allocation))


def choose_controls(calibration, y, predicted, cfg):
    target, distribution, _ = predicted
    clusters = [k[0] for k in calibration["ids"]]
    count = Counter(clusters)
    weights = np.asarray([1/count[c] for c in clusters])
    target_risk = (target-y[:, None])**2
    memory = int(np.average(target_risk, axis=0, weights=weights).argmin())
    reference = target_risk[:,memory]
    candidate = distribution["phys"][:, :len(ALLOCATIONS)]
    losses = np.where(np.isfinite(candidate), (candidate-y[:,None,None])**2, reference[:,None,None])
    arch_risk = np.average(losses, axis=0, weights=weights)
    best = np.unravel_index(arch_risk.argmin(), arch_risk.shape)
    row, allocation, op = np.where(np.isfinite(candidate))
    features = rank_inputs(calibration, row, allocation, op)
    gain = reference[row] - losses[row, allocation, op]
    w = weights[row]/(len(ALLOCATIONS)*calibration["mask"].sum(axis=1)[row])
    ranker = Ridge(alpha=cfg["ridge"]).fit(features, gain, sample_weight=w)
    return memory, best, ranker, arch_risk, np.average(target_risk, axis=0, weights=weights)


def predictions_for_holdout(data, predicted, memory, finite, rank):
    p, geom, glob = predicted
    selected = p[:,memory]
    row, alloc, op = np.where(np.isfinite(geom["phys"][:, :len(ALLOCATIONS)]))
    offers = np.full((len(data["ids"]), len(ALLOCATIONS), len(ROLES)), -np.inf)
    offers[row,alloc,op] = rank.predict(rank_inputs(data, row, alloc, op))
    shape = offers.shape
    winners = np.argmax(offers.reshape(shape[0],-1), axis=1)
    a, k = np.unravel_index(winners, shape[1:])
    i = np.arange(len(winners))
    dynamic = np.isfinite(offers[i,a,k])
    def available(x):
        return np.where(np.isfinite(x), x, selected)
    scores = dict(target3=p[:,2], target_tuned=selected, global_rg=available(glob),
        learned=available(geom["phys"][i,a,k]), swap=available(geom["alt"][i,a,k]),
        static_only=available(geom["zero"][i,a,k]), finite=available(geom["phys"][:, finite[0], finite[1]]),
        additional_32_bytes=available(geom["phys"][i,-1,k]))
    for j, role in enumerate(ROLES):
        scores[f"fixed/{role}"] = available(geom["phys"][:,0,j])
    return scores, [(ALLOCATIONS[x], ROLES[y]) if ok else None for x, y, ok in zip(a, k, dynamic, strict=True)]


def run_fold(job):
    cfg, temp, data, outcome, held = job
    started = perf_counter()
    fold_map = cfg["sequence_folds"]
    calibration = (held+1) % 5
    train = select_rows(data, fold_map, set(range(5))-{held,calibration})
    tune = select_rows(data, fold_map, {calibration})
    fit = fit_predictors(cfg, train, {k:outcome[k] for k in train["ids"]})
    labels = np.array([outcome[k] is not None for k in tune["ids"]], dtype=int)
    memory, finite, rank, arch_risk, histories = choose_controls(tune, labels, probabilities(fit, tune, interventions=False), cfg)
    final = select_rows(data, fold_map, set(range(5))-{held})
    test = select_rows(data, fold_map, {held})
    fitted = fit_predictors(cfg, final, {k:outcome[k] for k in final["ids"]})
    pred, actions = predictions_for_holdout(test, probabilities(fitted,test,interventions=True), memory, finite, rank)
    model = MODELS / f"{temp}_fold{held}.joblib"
    joblib.dump(dict(fitted=fitted, memory=memory, finite=finite, rank=rank), model, compress=3)
    fit_groups = sorted({k[0] for k in final["ids"]})
    test_groups = sorted({k[0] for k in test["ids"]})
    if set(fit_groups) & set(test_groups) or any(fold_map[k[0]] == held for k in outcome):
        raise ValueError("T07 outer group leakage")
    return dict(temperature_k=temp, held=held, calibration=calibration, fit_groups=fit_groups, test_groups=test_groups,
        test_ids=test["ids"], actions=actions, prediction={arm:p.tolist() for arm,p in pred.items()},
        calibration_target_risk=histories.tolist(), calibration_geometry_risk=arch_risk.tolist(),
        tuned_history=memory+1, finite=(ALLOCATIONS[finite[0]], ROLES[finite[1]]),
        rank_coef=rank.coef_.tolist(), rank_intercept=float(rank.intercept_),
        model=str(model), model_sha256=digest(model), seconds=perf_counter()-started)


def predict(workers):
    if PRED.exists():
        raise FileExistsError(PRED)
    cfg, _, _ = registered()
    if prior.git("rev-parse", f"HEAD:{PREFIX}") != prior.git("hash-object", str(PREFIX)):
        raise ValueError("seal observed physical inputs before model fit")
    prefix = native.read_gzip(PREFIX)
    if prefix["config_sha256"] != digest(CONFIG):
        raise ValueError("physical prefixes do not match frozen configuration")
    registered_outcomes = locked_label_index()
    per_temp = {temp: assemble(prefix["records"], temp) for temp in cfg["temperatures"]}
    if set(registered_outcomes) != {k for v in per_temp.values() for k in v["ids"]}:
        raise ValueError("the prefix-only eligibility does not match frozen T07 risk labels")
    MODELS.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    # The worker never receives the held protein fold's outcomes.
    jobs = [(cfg,temp,data,{k:registered_outcomes[k] for k in data["ids"] if cfg["sequence_folds"][k[0]] != held},held)
            for temp,data in per_temp.items() for held in range(5)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(run_fold,jobs))
    native.writez(PRED, dict(config_sha256=digest(CONFIG), prefix_sha256=digest(PREFIX), workers=workers,
                            wall_s=perf_counter()-start, worker_s=sum(r["seconds"] for r in records), records=records))


def analyze(cfg, rows):
    result = {}
    for temp in cfg["temperatures"]:
        for replica in (None, 0, 1):
            group = [r for r in rows if r["key"][1]==temp and (replica is None or r["key"][2]==replica)]
            positives = [r for r in group if r["onset"] is not None]
            coverage = dict(windows=len(group), clusters=len({r["key"][0] for r in group}), positives=len(positives),
                positive_clusters=len({r["key"][0] for r in positives}),
                positive_episodes=len({(*r["key"][:4],r["onset"]) for r in positives}), mapped=sum(r["action"] is not None for r in group))
            arms = sorted(group[0]["loss"])
            values = prior.equal_clusters((r["key"][0], [r["loss"][a] for a in arms]) for r in group)
            rng = np.random.default_rng(cfg["seed"])
            draws = values[rng.integers(0,len(values),size=(cfg["bootstrap_draws"],len(values)))].mean(1)
            tests = [(a,"target_tuned") for a in arms if a!="target_tuned"]
            tests += [("learned", control) for control in ("swap", "static_only", "finite", "global_rg")]
            comparisons = {}
            for a,b in tests:
                d = draws[:,arms.index(a)] - draws[:,arms.index(b)]
                interval = cfg["primary_interval"] if a == "learned" and b == "target_tuned" and replica is None else .95
                ci = np.quantile(d, [(1-interval)/2,(1+interval)/2]).tolist()
                point = float((values[:,arms.index(a)]-values[:,arms.index(b)]).mean())
                comparisons[f"{a}-{b}"] = dict(delta=point, ci=ci, interval=interval)
            key = f"{temp}/{'pooled' if replica is None else f'replica{replica}'}"
            result[key] = dict(coverage=coverage, means=dict(zip(arms,values.mean(0).tolist(),strict=True)), contrasts=comparisons,
                actions=dict(Counter(f"{r['action'][0]}/{r['action'][1]}" if r["action"] else "STOP" for r in group)))
    return result


def score():
    if SCORE.exists():
        raise FileExistsError(SCORE)
    cfg, _, _ = registered()
    for p in (CONFIG,PREFIX,PRED):
        if prior.git("rev-parse",f"HEAD:{p}") != prior.git("hash-object",str(p)):
            raise ValueError("seal independent probabilities before reading outcomes")
    p = native.read_gzip(PRED)
    if (p["config_sha256"],p["prefix_sha256"]) != (digest(CONFIG),digest(PREFIX)):
        raise ValueError("different prefix or configuration in frozen inference")
    labels = locked_label_index()
    rows = []
    for fold in p["records"]:
        for i,(key,action) in enumerate(zip(fold["test_ids"],fold["actions"],strict=True)):
            key = tuple(key)
            if cfg["sequence_folds"][key[0]] != fold["held"] or key[0] in fold["fit_groups"]:
                raise ValueError("scored protein group entered its estimator")
            onset = labels.pop(key)
            loss = {name:(p[i]-(onset is not None))**2 for name,p in fold["prediction"].items()}
            rows.append(dict(key=key,fold=fold["held"],action=action,onset=onset,loss=loss))
    if labels:
        raise ValueError("frozen T07 score coverage is incomplete")
    native.writez(SCORE, dict(predictions_sha256=digest(PRED),rows=rows))
    write(SUMMARY,dict(predictions_sha256=digest(PRED),scores_sha256=digest(SCORE),tracks=analyze(cfg,rows)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","extract","predict","score"))
    parser.add_argument("--workers",type=int,default=15)
    args = parser.parse_args()
    if args.stage in ("freeze","score"):
        {"freeze":freeze,"score":score}[args.stage]()
    else:
        {"extract":extract,"predict":predict}[args.stage](args.workers)
