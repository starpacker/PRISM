"""Measure matched T16 representation, physical rollout and path dependence."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import h5py
import joblib
import mdtraj as md
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prism import data
from prism.v3 import t16_dual_critics as kernel
from prism.v3 import t16_unfolding as event
from prism.v3.t03_dwell_reference import cdf_from_hazards
from prism.v3.t11_gyration_shape import measure
from prism.v3.t15_native_contacts import native_edges, project
from scripts import v3_mdcath_t16_expansion as expansion


old, io = expansion.original, expansion.io
DEST = expansion.DEST.with_name("mdcath_v3_t16_dual_critics_v1")
CONFIG, PREFIX, MODEL, FIT, PRED, RAW, SUMMARY, AUDIT = (DEST / p for p in (
    "config.json", "prefixes.json.gz", "models.joblib", "fit.json", "forecasts.json.gz", "scores.json.gz",
    "summary.json", "audit.json"))
REP_ARMS = ("static", "history", "geometry", "swap")
FAMILIES = ("logistic", "trees")
MODELS = ("var", "state")
ROLL_ARMS = (*MODELS, "diagonal", "repaired")
CONTRASTS = (("rep/history", "rep/static"), ("rep/geometry", "rep/history"), ("rep/geometry", "rep/swap"),
             ("roll/state", "roll/var"), ("roll/state", "roll/diagonal"), ("roll/state", "roll/repaired"),
             ("rep/history", "roll/state"))


def freeze():
    if CONFIG.exists():
        raise FileExistsError(CONFIG)
    old_cfg, _ = expansion.registered()
    io.committed(expansion.CONFIG, expansion.TRAIN, expansion.SUMMARY, expansion.AUDIT)
    s = json.loads(expansion.SUMMARY.read_bytes())
    if not s["coverage_supported"] or not json.loads(expansion.AUDIT.read_bytes())["exact"]:
        raise ValueError("T16 requires sufficient independent risk coverage")
    sources = (Path(__file__), Path(kernel.__file__), Path(event.__file__), Path(expansion.__file__),
               expansion.CONFIG, expansion.TRAIN, expansion.SUMMARY, expansion.AUDIT)
    io.WRITE(CONFIG, dict(
        commit=io.support.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): io.DIGEST(p) for p in sources},
        independent_labels={
            str(path): io.support.git("rev-parse", f"HEAD:{path}") for path in (expansion.LABELS, expansion.DEVELOPMENT)},
        horizon=100, lead_count=96, temperature=450, stride_ns=old_cfg["stride_ns"], origins=old_cfg["origins"],
        widths=old_cfg["observed_frames"], event_thresholds=old_cfg["event_thresholds"],
        native_thresholds=old_cfg["native_thresholds"], dwell=old_cfg["dwell_frames"],
        physical_leads=[1, 20, 50, 100], draws=64, seeds=[161131, 161671, 162317],
        bootstrap_seed=161843, bootstrap_draws=6000, minimum_brier_gain=.01,
        noise_scales=[.65, .85, 1., 1.2], permutations=8, float64_state_bytes=72,
        binding="The same native target coordinates and common static quantities are available to all arms. "
                "The auxiliary averages nonnative C-alpha distances over a named group of 6–12 pairs "
                "between different regular SSEs, picked by reference distance. The control reassigns those "
                "pairs to disjoint atom support with matched static distances and sequence separation. "
                "Both arms preserve the target histories and fall back exactly to the history-only probe "
                "where a valid paired binding is absent.",
        training="Only fit groups train trajectories and direct right-censored hazards. The calibration "
                 "cohort chooses one shared direct model family on the target-only arm. Each physical "
                 "kernel uses calibration endpoint CRPS and no event loss for its innovation scale. "
                 "The diagonal arm uses the same nonlinear conditional mean, one-step marginal innovation "
                 "variances and calibration scale as the full-covariance arm. Full-path re-pairing of "
                 "the state arm keeps all three empirical marginal paths exactly.",
        independence="Generate all forecasts using three physically projected frames, their declared time "
                     "and static references only. Prognosis is evaluated on the original 100 ns eligible "
                     "windows with identifiable onset CDF Brier and physical CRPS. Censoring masks leads "
                     "whose onset status was unobserved, with a known first onset determining all later leads. "
                     "Keep unseen and independent R4 separate. Seal predictions before scoring. "
                     "Do not open historical test or confirmation."))


def registered():
    cfg = json.loads(CONFIG.read_bytes())
    if any(io.DIGEST(Path(path)) != digest for path, digest in cfg["sources"].items()):
        raise ValueError("frozen T16 critic sources changed")
    old_cfg, root = expansion.registered()
    return cfg, old_cfg, root


def support_bank(reference, secondary):
    n = len(reference)
    segments = np.cumsum(np.r_[True, secondary[1:] != secondary[:-1]])
    i, j = np.triu_indices(n, 8)
    distance = np.linalg.norm(reference[i]-reference[j], axis=-1)
    possible = ((distance >= .8) & (distance <= 1.25) & (secondary[i] != 0)
                & (secondary[j] != 0) & (segments[i] != segments[j]))
    pairs = np.column_stack((i[possible], j[possible]))
    lengths = distance[possible]
    ordered = np.argsort(lengths, kind="stable")
    for size in (12, 9, 6):
        if len(pairs) < size:
            continue
        anchor = ordered[:size]
        remainder = np.flatnonzero(~np.isin(pairs, pairs[anchor]).any(1))
        if len(remainder) < size:
            continue
        length_mismatch = abs(lengths[anchor, None]-lengths[None, remainder])
        seq = np.diff(pairs, axis=1).ravel()
        cost = length_mismatch + .001*abs(seq[anchor, None]-seq[None, remainder])
        # Prefer assignments wholly inside the static distance caliper.
        ii, jj = linear_sum_assignment(cost+10.*(length_mismatch > .08))
        if np.max(length_mismatch[ii, jj]) <= .08:
            return pairs[anchor], pairs[remainder[jj]], float(length_mismatch[ii, jj].mean())
    return np.empty((0, 2), dtype=int), np.empty((0, 2), dtype=int), None


def project_one(job):
    cfg, root, source, track, replicas = job
    path = root/source["file"]
    before = old.file_tag(path)
    if before != source["file_stat"]:
        raise ValueError("T16 critic source differs from its sealed cohort")
    rep = data.inspect_mdcath(path, cfg["temperature"], replicas[0])
    masses, _, bonds = data.atom_metadata(rep)
    rows = []
    with h5py.File(path, "r") as stream:
        domain = data.md_group(stream)
        records = data.mdcath_pdb_records(domain)
        ref = np.asarray([[float(line[i:i+8]) for i in (30, 38, 46)] for line in records]) * .1
        atom_ids, topology, ss0, names = old.backbone_reference(records, data.md_residue_keys(records), ref, bonds)
        ca = atom_ids[:, 1]
        edges, _ = native_edges(ref[ca])
        radius = float(measure(ref[None], masses)[0][0])
        regular = ss0 != 0
        near, swap, mismatch = support_bank(ref[ca], ss0)
        roles = {"geometry": near, "swap": swap}
        capacity = [len(edges), int(regular.sum())]
        static = [*np.log(np.maximum(capacity, 1)), radius]
        source_support = {k: [[names[a], names[b]] for a, b in v] for k, v in roles.items()}
        for replica in replicas:
            coords = domain[str(cfg["temperature"])][str(replica)]["coords"]
            origins = [o for o in cfg["origins"] if o < len(coords) and min(capacity) > 0]
            if not origins:
                continue
            grid = np.asarray(origins)[:, None]+np.arange(1-cfg["widths"], 1)
            # The reader sees only the listed prefixes. No development trajectory archive is loaded here.
            xyz = coords[grid.ravel()] * .1
            counts, _ = project(xyz[:, ca], edges, {})
            rg = measure(xyz, masses)[0]
            ss = old.dssp_codes(md.compute_dssp(md.Trajectory(xyz[:, atom_ids.ravel()], topology), simplified=True))
            loss = np.mean(ss[:, regular] != ss0[regular], axis=1)
            target = np.column_stack((counts/len(edges), rg/radius, loss)).reshape(len(origins), cfg["widths"], 3)
            aux = {}
            for arm, pairs in roles.items():
                if len(pairs):
                    i, j = ca[pairs].T
                    base = np.linalg.norm(ref[i]-ref[j], axis=-1)
                    delta = np.linalg.norm(xyz[:, i]-xyz[:, j], axis=-1) - base
                    aux[arm] = delta.mean(-1).reshape(len(origins), cfg["widths"])
                else:
                    aux[arm] = np.zeros((len(origins), cfg["widths"]))
            for i, origin in enumerate(origins):
                if event.eligible(target[i], cfg["native_thresholds"]):
                    rows.append(dict(track=track, identity=source["system"], cluster=source["cluster"],
                                     replica=replica, origin=origin, state=target[i].tolist(),
                                     geometry=aux["geometry"][i].tolist(), swap=aux["swap"][i].tolist(),
                                     static=static, capacity=capacity, matched=bool(len(near)),
                                     mismatch_nm=mismatch, bindings=source_support))
    if old.file_tag(path) != before:
        raise ValueError("T16 critic source changed during its permitted projection")
    return rows


def locations(cfg, group_cfg, root, workers):
    jobs = []
    for track in ("fit", "calibration", "unseen", "replica4"):
        for source in group_cfg["roster"]["fit" if track == "replica4" else track]:
            jobs.append((cfg, root, source, track, group_cfg["replicas"][track]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        blocks = list(pool.map(project_one, jobs))
    rows = [r for block in blocks for r in block]
    risks = json.loads(expansion.SUMMARY.read_bytes())["cells"]
    if Counter(r["track"] for r in rows) != {k: risks[k]["450"]["100"]["eligible"] for k in risks}:
        raise ValueError("T16 reference eligibility denominator changed")
    if len({identity(r) for r in rows}) != len(rows):
        raise ValueError("T16 eligible windows are not unique")
    return rows


def collect(workers):
    cfg, group_cfg, root = registered()
    io.committed(CONFIG)
    start = perf_counter()
    rows = locations(cfg, group_cfg, root, workers)
    io.seal(PREFIX, dict(config=io.DIGEST(CONFIG), rows=rows, wall_s=perf_counter()-start))


def identity(row):
    return tuple(row[k] for k in ("track", "identity", "cluster", "replica", "origin"))


def static_vectors(reference):
    cap = [len(reference["native_edge_addresses"]), len(reference["reference_regular"])]
    return [*np.log(np.maximum(cap, 1)), reference["reference_rg_nm"]]


def values_by_trajectory(doc):
    return {(r["track"], r["identity"], r["cluster"], r["replica"]): np.asarray(r["values"])
            for p in doc["rows"] for r in p["trajectories"] if r["failure"] is None}


def verify_prefixes(rows, trajectories):
    for row in rows:
        t = row["origin"]
        p = trajectories[identity(row)[:-1]][t-2:t+1]
        if not np.array_equal(np.asarray(row["state"]), p):
            raise ValueError("T16 causal physical prefixes do not match the frozen readout")


def prediction_design(rows):
    base = np.array([[*r["static"], np.log1p(r["origin"])/5.] for r in rows])
    state = np.array([r["state"] for r in rows]).reshape(len(rows), 9)
    x = np.column_stack((base, state))
    return dict(static=base, history=x, geometry=np.column_stack((x, [r["geometry"] for r in rows])),
                swap=np.column_stack((x, [r["swap"] for r in rows])))


def hazard_training(rows, x, labels, lead_count):
    cap = np.asarray([labels[identity(r)]["identifiable_through"] for r in rows])
    onset = np.asarray([labels[identity(r)]["event_lead"] or lead_count+1 for r in rows])
    ends = np.minimum(cap, onset)
    leads = np.arange(1, lead_count+1)
    cases, lead_index = np.nonzero(leads[None] <= ends[:, None])
    t = leads[lead_index]
    return hazards(x[cases], t), t == onset[cases]


def hazards(x, leads):
    t = leads/100.
    return np.column_stack((x, t, np.square(t), np.log1p(leads)/5.))


def representation(model, rows, lead_count):
    age = np.tile(np.arange(1, lead_count+1), len(rows))
    design = prediction_design(rows)
    matched = np.asarray([r["matched"] for r in rows])
    outputs = {}
    for arm in REP_ARMS:
        x = hazards(np.repeat(design[arm], lead_count, axis=0), age)
        z = model[arm].predict_proba(x)[:, 1].reshape(len(rows), lead_count)
        outputs[arm] = cdf_from_hazards(z)
        if arm in {"geometry", "swap"}:
            outputs[arm][~matched] = outputs["history"][~matched]
    return outputs


def cluster_average(rows, value):
    buckets = defaultdict(list)
    for r, x in zip(rows, value, strict=True):
        if x is not None:
            buckets[r["cluster"]].append(x)
    return float(np.mean([np.mean(v) for v in buckets.values()]))


def preparation(rows):
    return (np.array([r["state"] for r in rows]), np.array([r["static"][:3] for r in rows]),
            np.array([r["origin"] for r in rows]), np.array([r["capacity"] for r in rows]))


def crps(samples, future):
    n = len(samples)
    weight = (2*np.arange(n)+1-n).reshape(n, 1, 1)
    spread = (weight * np.sort(samples, axis=0)).sum(0)/n**2
    return np.abs(samples-future[None]).mean(0)-spread


def fit_all(cfg, rows):
    doc = io.READZ(expansion.TRAIN)
    fit = [r for r in rows if r["track"] == "fit"]
    calibration = [r for r in rows if r["track"] == "calibration"]
    native = values_by_trajectory(doc)
    verify_prefixes([*fit, *calibration], native)
    labels = {identity(r): r for r in old.compiled_labels(cfg_for_labels(cfg), doc["rows"])
              if r["horizon"] == cfg["horizon"] and r["eligible"]}
    start = perf_counter()
    states = [(np.asarray(r["values"]), static_vectors(p["reference"])) for p in doc["rows"]
              for r in p["trajectories"] if r["track"] == "fit" and r["failure"] is None]
    physical = {name: kernel.fit_kernel(states, conditioned=(name == "state")) for name in MODELS}
    phys_fit_s = perf_counter()-start
    scalar = np.asarray(cfg["physical_leads"])-1
    seed = cfg["seeds"][0]
    follow = [native[identity(r)[:-1]][r["origin"]+1:r["origin"]+cfg["horizon"]+1] for r in calibration]
    noise = np.random.default_rng(seed).standard_normal((len(calibration), 32, cfg["horizon"], 3))
    calibration_physical, chosen_scale = {}, {}
    start = perf_counter()
    for name, p in physical.items():
        risks = {}
        for scale in cfg["noise_scales"]:
            paths = kernel.rollout(p, *preparation(calibration), noise, scale=scale)
            risk = []
            for q, y in zip(paths, follow, strict=True):
                leads = scalar[scalar < len(y)]
                risk.append(float(crps(q[:, leads], y[leads]).mean()) if len(leads) else None)
            risks[str(scale)] = cluster_average(calibration, risk)
        calibration_physical[name] = risks
        chosen_scale[name] = float(min(risks, key=risks.get))
    phys_cal_s = perf_counter()-start
    start = perf_counter()
    design = prediction_design(fit)
    predictors, cal_rep = {}, {}
    for family in FAMILIES:
        models = {}
        for arm in REP_ARMS:
            x, y = hazard_training(fit, design[arm], labels, cfg["lead_count"])
            if family == "logistic":
                h = make_pipeline(StandardScaler(), LogisticRegression(C=.025, max_iter=300))
            else:
                h = HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=7, min_samples_leaf=130,
                    l2_regularization=5., learning_rate=.06, early_stopping=False, random_state=seed)
            models[arm] = h.fit(x, y)
        predictors[family] = models
        forecast = representation(models, calibration, cfg["lead_count"])
        cal_rep[family] = {a: cluster_average(calibration, [kernel.onset_loss(cdf, labels[identity(r)]["event_lead"],
            labels[identity(r)]["identifiable_through"]) for r,cdf in zip(calibration, p, strict=True)])
            for a,p in forecast.items()}
    chosen = min(cal_rep, key=lambda f: cal_rep[f]["history"])
    return dict(physical=physical, scales=chosen_scale, representation=predictors, family=chosen), dict(
        phys_calibration=calibration_physical, rep_calibration=cal_rep, fit_windows=len(fit),
        cal_windows=len(calibration), physical_fit_s=phys_fit_s, physical_cal_s=phys_cal_s,
        rep_fit_and_cal_s=perf_counter()-start)


def cfg_for_labels(cfg):
    return dict(origins=cfg["origins"], horizons=[cfg["horizon"]], observed_frames=cfg["widths"],
                event_thresholds=cfg["event_thresholds"], native_thresholds=cfg["native_thresholds"],
                dwell_frames=cfg["dwell"])


def read_prefix():
    io.committed(CONFIG, PREFIX)
    saved = io.READZ(PREFIX)
    if saved["config"] != io.DIGEST(CONFIG):
        raise ValueError("T16 condition changed before reading prefix")
    return saved


def fit():
    cfg, _, _ = registered()
    models, stats = fit_all(cfg, read_prefix()["rows"])
    with MODEL.open("xb") as stream:
        joblib.dump(models, stream, compress=3)
    io.WRITE(FIT, stats | dict(config=io.DIGEST(CONFIG), prefix=io.DIGEST(PREFIX), model=io.DIGEST(MODEL)))


def window_cdf(states, dwell):
    lead = event.first_onsets(states, dwell)
    grid = np.arange(1, states.shape[-1]-dwell+2)
    return ((lead[..., None] > 0) & (lead[..., None] <= grid)).mean(axis=1)


def path_readout(paths, cfg):
    met = (paths-np.asarray(cfg["event_thresholds"]))*[-1., 1., 1.] > 0.
    return window_cdf(met.all(-1), cfg["dwell"]), np.stack(
        [window_cdf(met[..., j], cfg["dwell"]) for j in range(3)], axis=1)


def physical_output(cfg, rows, models, seed):
    n = len(rows)
    noise = np.random.default_rng(seed).standard_normal((n, cfg["draws"], cfg["horizon"], 3))
    inputs = preparation(rows)
    out = {}
    leads = np.asarray(cfg["physical_leads"])-1
    for arm in (*MODELS, "diagonal"):
        name = "state" if arm == "diagonal" else arm
        paths = kernel.rollout(models["physical"][name], *inputs, noise, scale=models["scales"][name], diagonal=arm=="diagonal")
        joint, marginal = path_readout(paths, cfg)
        samples = paths[:, :, leads]
        out[arm] = dict(joint=joint.tolist(), marginal=marginal.tolist(), lead_samples=samples.tolist(),
                        sha256=[sha256(p.tobytes()).hexdigest() for p in paths])
        if arm == "state":
            rng = np.random.default_rng(seed+4901)
            cdfs = []
            for _ in range(cfg["permutations"]):
                partner = kernel.re_pair(paths, rng)
                predicted, permuted = path_readout(partner, cfg)
                if not np.array_equal(permuted, marginal):
                    raise ValueError("T16 re-pairing changed an empirical marginal")
                cdfs.append(predicted)
            out["repaired"] = np.stack(cdfs, axis=1).tolist()
    return out


def predict(cfg, models, rows):
    rep = {f: {a:x.tolist() for a,x in representation(m, rows, cfg["lead_count"]).items()}
           for f,m in models["representation"].items()}
    roll = [physical_output(cfg, rows, models, seed) for seed in cfg["seeds"]]
    return dict(keys=[identity(r) for r in rows], family=models["family"], representation=rep, physical=roll)


def forecast():
    cfg, _, _ = registered()
    io.committed(MODEL, FIT)
    f = json.loads(FIT.read_bytes())
    if (f["config"], f["prefix"], f["model"]) != tuple(io.DIGEST(p) for p in (CONFIG,PREFIX,MODEL)):
        raise ValueError("T16 model inputs changed")
    start = perf_counter()
    rows = [r for r in read_prefix()["rows"] if r["track"] in {"unseen","replica4"}]
    p = predict(cfg, joblib.load(MODEL), rows)
    io.seal(PRED, p | dict(prefix=io.DIGEST(PREFIX), model=io.DIGEST(MODEL), wall_s=perf_counter()-start))


def independent(cfg):
    io.committed(PRED, *map(Path, cfg["independent_labels"]))
    for k,v in cfg["independent_labels"].items():
        if io.support.git("rev-parse", f"HEAD:{k}") != v:
            raise ValueError("T16 expected independent labels changed")
    p = io.READZ(PRED)
    if (p["prefix"], p["model"]) != (io.DIGEST(PREFIX), io.DIGEST(MODEL)):
        raise ValueError("T16 forecast does not use frozen inputs")
    labels = {identity(r): r for r in io.READZ(expansion.LABELS)["rows"]
               if r["horizon"] == cfg["horizon"] and r["eligible"] and r["track"] in {"unseen","replica4"}}
    paths = values_by_trajectory(io.READZ(expansion.DEVELOPMENT))
    return p, labels, paths


def losses(cfg, p, source_labels, native):
    rows = [r for r in read_prefix()["rows"] if r["track"] in {"unseen", "replica4"}]
    verify_prefixes(rows, native)
    keys = [tuple(key) for key in p["keys"]]
    if keys != [identity(r) for r in rows] or set(keys) != set(source_labels):
        raise ValueError("T16 scored windows differ from the frozen eligible risk set")
    scored = []
    for i, key in enumerate(keys):
        row = source_labels[key]
        cap = row["identifiable_through"]
        if not cap:
            scored.append(dict(key=key, matched=rows[i]["matched"], status=row["status"], risk={}))
            continue
        target = row["event_lead"]
        def error(cdf):
            return kernel.onset_loss(cdf, target, cap)
        rep = {f: {a:error(z[i]) for a,z in v.items()} for f,v in p["representation"].items()}
        result = {f"rep/{a}": value for a, value in rep[p["family"]].items()}
        vols, margins, endpoints = {}, {}, {}
        indices = np.asarray(cfg["physical_leads"])-1
        truth = native[key[:-1]][key[-1]+1:key[-1]+1+cfg["horizon"]]
        valid = indices < len(truth)
        for a in ROLL_ARMS:
            if a == "repaired":
                losses_ = [error(z) for seed in p["physical"] for z in seed[a][i]]
                result["roll/"+a] = float(np.mean(losses_))
                endpoints[a] = float(np.mean([z[-1] for seed in p["physical"] for z in seed[a][i]]))
            else:
                result["roll/"+a] = float(np.mean([error(seed[a]["joint"][i]) for seed in p["physical"]]))
                endpoints[a] = float(np.mean([seed[a]["joint"][i][-1] for seed in p["physical"]]))
                vols[a] = np.mean([crps(np.asarray(seed[a]["lead_samples"][i])[:,valid], truth[indices[valid]])
                                   for seed in p["physical"]], axis=0).tolist()
                margins[a] = [float(np.mean([kernel.onset_loss(seed[a]["marginal"][i][j], y, cap)
                                            for seed in p["physical"]])) for j,y in enumerate(row["components"])]
        scored.append(dict(key=key, matched=rows[i]["matched"], status=row["status"], risk=result, diagnostic_rep=rep,
                          physical=vols, valid_leads=valid.tolist(), marginal=margins, terminal=endpoints))
    return scored


def summarize(cfg, scored):
    out = {}
    for track in ("unseen", "replica4"):
        all_rows = [r for r in scored if r["key"][0] == track]
        rows = [r for r in all_rows if r["risk"]]
        groups = sorted({r["key"][2] for r in rows})
        cells = [[r for r in rows if r["key"][2] == g] for g in groups]
        rng = np.random.default_rng(cfg["bootstrap_seed"])
        selections = rng.integers(len(cells), size=(cfg["bootstrap_draws"], len(cells)))
        names = tuple(rows[0]["risk"])
        matrix = np.array([[np.mean([r["risk"][a] for r in rs]) for a in names] for rs in cells])
        interval = .05/(len(CONTRASTS)*2)
        paired = {}
        for a,b in CONTRASTS:
            d = matrix[:, names.index(b)] - matrix[:, names.index(a)]
            paired[f"{a} vs {b}"] = dict(gain=float(d.mean()),
                                         ci=np.quantile(d[selections].mean(1), [interval/2,1-interval/2]).tolist())
        phys = {}
        for a in (*MODELS, "diagonal"):
            by_lead = []
            for idx in range(len(cfg["physical_leads"])):
                cluster_readings = []
                for rs in cells:
                    cell = [r["physical"][a][sum(r["valid_leads"][:idx])] for r in rs if r["valid_leads"][idx]]
                    if cell:
                        cluster_readings.append(np.mean(cell, axis=0))
                by_lead.append(np.mean(cluster_readings, axis=0).tolist() if cluster_readings else None)
            phys[a] = by_lead
        out[track] = dict(windows=len(all_rows), scored=len(rows), statuses=dict(Counter(r["status"] for r in all_rows)),
            clusters=len(groups), matched_geometry=sum(r["matched"] for r in rows), means=dict(zip(names,matrix.mean(0))),
            paired=paired, crps=phys, paired_interval=1.-interval,
            alternate_head={f: {a:float(np.mean([np.mean([r["diagnostic_rep"][f][a] for r in rs])
                                      for rs in cells])) for a in REP_ARMS} for f in FAMILIES},
            marginal={a:np.mean([np.mean([r["marginal"][a] for r in rs],axis=0) for rs in cells],axis=0).tolist()
                      for a in (*MODELS, "diagonal")},
            terminal={a:float(np.mean([np.mean([r["terminal"][a] for r in rs]) for rs in cells])) for a in ROLL_ARMS})
    return out


def score():
    cfg, _, _ = registered()
    p, label, native = independent(cfg)
    start = perf_counter()
    raw = losses(cfg, p, label, native)
    io.seal(RAW, raw)
    tracks = summarize(cfg, raw)
    aux_ready = all(
        row["paired"]["rep/geometry vs rep/history"]["gain"] >= cfg["minimum_brier_gain"]
        and row["paired"]["rep/geometry vs rep/history"]["ci"][0] > 0.
        and row["paired"]["rep/geometry vs rep/swap"]["ci"][0] > 0. for row in tracks.values())
    io.WRITE(SUMMARY, dict(tracks=tracks, family=p["family"], auxiliary_screen_pass=aux_ready,
                           raw=io.DIGEST(RAW), forecast=io.DIGEST(PRED), wall_s=perf_counter()-start))


def verify(workers):
    cfg, old_cfg, root = registered()
    p, label, native = independent(cfg)
    start = perf_counter()
    rows = locations(cfg, old_cfg, root, workers)
    if rows != read_prefix()["rows"]:
        raise ValueError("T16 native legal prefix replay failed")
    fresh, _ = fit_all(cfg, rows)
    hold = [r for r in rows if r["track"] in {"unseen","replica4"}]
    new = predict(cfg, fresh, hold)
    for k,v in new.items():
        if json.loads(json.dumps(v)) != p[k]:
            raise ValueError("T16 independent forecast refit replay failed")
    raw = losses(cfg, p, label, native)
    if json.loads(json.dumps(raw)) != io.READZ(RAW):
        raise ValueError("T16 Brier, physical or marginal score replay failed")
    io.WRITE(AUDIT, dict(exact=True, prefix_rows=len(rows), scored_windows=len(hold),
                         path_time_points=len(hold)*len(cfg["seeds"])*cfg["draws"]*cfg["horizon"]*3,
                         wall_s=perf_counter()-start))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze","collect","fit","forecast","score","verify"))
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    if args.stage in {"collect","verify"}:
        globals()[args.stage](args.workers)
    else:
        globals()[args.stage]()


if __name__ == "__main__":
    main()
